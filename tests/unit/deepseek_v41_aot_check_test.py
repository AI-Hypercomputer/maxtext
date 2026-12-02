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

"""CPU unit tests for DeepSeek-V4.1 AOT compilation gates, vision HLO checks, and MoE/remat invariants."""

from __future__ import annotations

import importlib.util
import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest

try:
  import torch
  from tests.utils.deepseek_v41.reference import multimodal  # pylint: disable=g-import-not-at-top

  HAS_TORCH = True
except ImportError:
  torch = None  # type: ignore[assignment]
  multimodal = None  # type: ignore[assignment]
  HAS_TORCH = False

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attentions
from tests.utils import linen_wrappers
from maxtext.layers import moe
from maxtext.models import deepseek4
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils import deepseek_v41_mm_testing as mm_testing
from tests.utils.test_helpers import get_test_config_path

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[2]
_AOT_CHECK_PY_PATH = _REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/aot_check.py"


def _load_aot_check_module() -> Any:
  """Loads `tests/end_to_end/tpu/deepseek/v4.1-flash/aot_check.py` as a module."""
  spec = importlib.util.spec_from_file_location("ds41_aot_check_unit", _AOT_CHECK_PY_PATH)
  if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load module spec from {_AOT_CHECK_PY_PATH}")
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


class DeepSeekV41AotCheckAndTrainInvariantsTest(unittest.TestCase):
  """Tests DeepSeek-V4.1 AOT HBM/vision checks and MoE/remat training invariants."""

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    num_devices = len(jax.devices())
    fsdp_par = 2 if num_devices >= 2 else 1
    ep_par = 2 if num_devices >= 4 else 1
    cls.cfg_scanned = mm_testing.mini_vision_maxtext_config(
        scan_layers=True,
        dtype="float32",
        weight_dtype="bfloat16",
        dtype_mm="float32",
        matmul_precision="highest",
        remat_policy="none",
        ds41_activation_quant=False,
        per_device_batch_size=1.0,
        ici_fsdp_parallelism=fsdp_par,
        ici_expert_parallelism=ep_par,
        max_target_length=40,
        tokenizer_path=mm_testing.OFFLINE_TOKENIZER_PATH,
        ds41_engram_compressed_vocab_size=0,
    )

  def setUp(self) -> None:
    super().setUp()
    self.tmp_root = Path(tempfile.mkdtemp(prefix="ds41_aot_unit_"))
    self.addCleanup(shutil.rmtree, self.tmp_root, ignore_errors=True)

  @pytest.mark.scheduled_only
  def test_aot_check_cpu_mini_with_and_without_images(self) -> None:
    """Tests `aot_check.py` forward compilation, full `[B, S, V]` output shape, vision HLO markers, and HBM."""
    aot_mod = _load_aot_check_module()

    # Check E2E and benchmark preset specifications.
    for p_name in (
        "tpu7x_64c_text_scanned_fwd",
        "tpu7x_64c_text_unscanned_fwd",
        "tpu7x_64c_mm_scanned_fwd",
        "tpu7x_64c_mm_unscanned_fwd",
        "tpu7x_64c_mm_prefill_2048",
        "tpu7x_64c_text_prefill_2048",
    ):
      spec = aot_mod.get_preset_spec(p_name)
      self.assertEqual(spec["mode"], "forward")
      self.assertFalse(spec["overrides"]["ds41_activation_quant"])
      self.assertEqual(spec["overrides"]["dtype"], "float32")
      self.assertEqual(spec["overrides"]["weight_dtype"], "bfloat16")
      self.assertEqual(spec["overrides"]["remat_policy"], "none")
      self.assertEqual(spec["max_hbm_gib"], 85.0)
    spec_mm_train = aot_mod.get_preset_spec("tpu7x_64c_mm_train_adamw")
    self.assertEqual(spec_mm_train["mode"], "train")
    self.assertTrue(spec_mm_train["overrides"]["ds41_activation_quant"])
    self.assertTrue(spec_mm_train["overrides"]["freeze_vision_encoder_params"])
    self.assertEqual(spec_mm_train["max_hbm_gib"], 85.0)

    for p_name in ("tpu7x_64c_text_train_sgd_b1", "tpu7x_64c_text_train_sgd_b0125"):
      spec = aot_mod.get_preset_spec(p_name)
      self.assertEqual(spec["mode"], "train")
      self.assertFalse(spec["with_images"])
      self.assertFalse(spec["expect_vision_in_hlo"])
      self.assertEqual(spec["max_hbm_gib"], 85.0)
      self.assertTrue(spec["overrides"]["use_multimodal"])
      self.assertTrue(spec["overrides"]["freeze_vision_encoder_params"])
      self.assertEqual(spec["overrides"]["max_target_length"], 1024)
      self.assertEqual(spec["overrides"]["opt_type"], "sgd")

    for p_name in ("tpu7x_64c_mm_bench_min_remat", "tpu7x_64c_mm_bench_full_remat"):
      spec = aot_mod.get_preset_spec(p_name)
      self.assertEqual(spec["mode"], "train")
      self.assertTrue(spec["with_images"])
      self.assertTrue(spec["expect_vision_in_hlo"])
      self.assertEqual(spec["max_hbm_gib"], aot_mod.BENCH_MAX_HBM_GIB)
      self.assertEqual(spec["overrides"]["compile_topology"], "tpu7x-128")
      self.assertTrue(spec["overrides"]["use_multimodal"])
      self.assertTrue(spec["overrides"]["freeze_vision_encoder_params"])
      self.assertEqual(spec["overrides"]["max_num_images_per_example"], 4)
      self.assertEqual(spec["overrides"]["max_target_length"], 4096)

    spec_64c_txt_min = aot_mod.get_preset_spec("tpu7x_64c_text_bench_min_remat")
    self.assertEqual(spec_64c_txt_min["mode"], "train")
    self.assertFalse(spec_64c_txt_min["with_images"])
    self.assertFalse(spec_64c_txt_min["expect_vision_in_hlo"])
    self.assertEqual(spec_64c_txt_min["max_hbm_gib"], aot_mod.BENCH_MAX_HBM_GIB)
    self.assertEqual(spec_64c_txt_min["overrides"]["compile_topology"], "tpu7x-128")
    self.assertFalse(spec_64c_txt_min["overrides"]["use_multimodal"])
    self.assertFalse(spec_64c_txt_min["overrides"]["freeze_vision_encoder_params"])
    self.assertEqual(spec_64c_txt_min["overrides"]["max_target_length"], 4096)

    for p_name in ("tpu7x_128c_mm_bench_min_remat", "tpu7x_128c_mm_bench_full_remat"):
      spec = aot_mod.get_preset_spec(p_name)
      self.assertEqual(spec["mode"], "train")
      self.assertTrue(spec["with_images"])
      self.assertTrue(spec["expect_vision_in_hlo"])
      self.assertEqual(spec["max_hbm_gib"], aot_mod.BENCH_MAX_HBM_GIB)
      self.assertEqual(spec["overrides"]["compile_topology"], "tpu7x-256")
      self.assertTrue(spec["overrides"]["use_multimodal"])
      self.assertTrue(spec["overrides"]["freeze_vision_encoder_params"])
      self.assertEqual(spec["overrides"]["max_num_images_per_example"], 4)
      self.assertEqual(spec["overrides"]["max_target_length"], 4096)

    spec_128c_txt_min = aot_mod.get_preset_spec("tpu7x_128c_text_bench_min_remat")
    self.assertEqual(spec_128c_txt_min["mode"], "train")
    self.assertFalse(spec_128c_txt_min["with_images"])
    self.assertFalse(spec_128c_txt_min["expect_vision_in_hlo"])
    self.assertEqual(spec_128c_txt_min["max_hbm_gib"], aot_mod.BENCH_MAX_HBM_GIB)
    self.assertEqual(spec_128c_txt_min["overrides"]["compile_topology"], "tpu7x-256")
    self.assertFalse(spec_128c_txt_min["overrides"]["use_multimodal"])
    self.assertFalse(spec_128c_txt_min["overrides"]["freeze_vision_encoder_params"])
    self.assertEqual(spec_128c_txt_min["overrides"]["max_target_length"], 4096)

    # Positive control 1: tpu7x_64c_mm_scanned_fwd (with_images=True) on CPU mini-twin.
    res_mm_scan = aot_mod.run_preset("tpu7x_64c_mm_scanned_fwd", cpu_mini=True, max_target_length_override=36)
    self.assertEqual(res_mm_scan["output_shape"], [int(self.cfg_scanned.global_batch_size_to_load), 36, 256])
    self.assertTrue(all(res_mm_scan["vision_hlo_markers"].values()))
    self.assertLessEqual(res_mm_scan["peak_hbm_gib"], 85.0)

    # Positive control 2: tpu7x_64c_text_scanned_fwd (with_images=False) on CPU mini-twin.
    res_txt_scan = aot_mod.run_preset("tpu7x_64c_text_scanned_fwd", cpu_mini=True, max_target_length_override=36)
    self.assertEqual(res_txt_scan["output_shape"], [int(self.cfg_scanned.global_batch_size_to_load), 36, 256])
    self.assertFalse(any(res_txt_scan["vision_hlo_markers"].values()))
    self.assertLessEqual(res_txt_scan["peak_hbm_gib"], 85.0)

    # Negative control 1: wrong expect_vision_in_hlo raises AssertionError.
    with self.assertRaises(AssertionError):
      aot_mod.run_preset(
          "tpu7x_64c_mm_scanned_fwd",
          cpu_mini=True,
          max_target_length_override=36,
          expect_vision_in_hlo_override=False,
      )
    with self.assertRaises(AssertionError):
      aot_mod.run_preset(
          "tpu7x_64c_text_scanned_fwd",
          cpu_mini=True,
          max_target_length_override=36,
          expect_vision_in_hlo_override=True,
      )

    # Negative control 2: impossible HBM ceiling raises AssertionError.
    with self.assertRaises(AssertionError):
      aot_mod.run_preset(
          "tpu7x_64c_mm_scanned_fwd",
          cpu_mini=True,
          max_target_length_override=36,
          max_hbm_gib_override=1e-9,
      )

    # Verify FrozenTopK and double-pass AOT presets and routing_mode coverage.
    self.assertEqual(
        aot_mod.E2E_PRESET_ORDER,
        (
            "tpu7x_64c_text_scanned_fwd",
            "tpu7x_64c_text_unscanned_fwd",
            "tpu7x_64c_mm_scanned_fwd",
            "tpu7x_64c_mm_scanned_fwd_frozen",
            "tpu7x_64c_mm_scanned_fwd_double",
            "tpu7x_64c_mm_scanned_fwd_frozen_b128",
            "tpu7x_64c_mm_scanned_fwd_double_b128",
            "tpu7x_64c_mm_unscanned_fwd",
            "tpu7x_64c_mm_unscanned_fwd_frozen",
            "tpu7x_64c_mm_unscanned_fwd_double",
            "tpu7x_64c_mm_unscanned_fwd_frozen_b128",
            "tpu7x_64c_mm_unscanned_fwd_double_b128",
            "tpu7x_64c_mm_prefill_2048",
            "tpu7x_64c_mm_prefill_2048_frozen",
            "tpu7x_64c_mm_prefill_2048_double",
            "tpu7x_64c_mm_prefill_2048_frozen_b128",
            "tpu7x_64c_mm_prefill_2048_double_b128",
            "tpu7x_64c_text_prefill_2048",
            "tpu7x_64c_mm_train_adamw",
        ),
    )
    for base_p, want_scan, want_seq in (
        ("tpu7x_64c_mm_scanned_fwd", True, 1024),
        ("tpu7x_64c_mm_unscanned_fwd", False, 1024),
        ("tpu7x_64c_mm_prefill_2048", True, 2048),
    ):
      for suffix, want_rmode, want_pdbs in (
          ("_frozen", "frozen_topk", 0.125),
          ("_double", "double_pass", 0.125),
          ("_frozen_b128", "frozen_topk", 1.0),
          ("_double_b128", "double_pass", 1.0),
      ):
        p_spec = aot_mod.get_preset_spec(f"{base_p}{suffix}")
        self.assertEqual(p_spec["mode"], "forward")
        self.assertEqual(p_spec["routing_mode"], want_rmode)
        self.assertTrue(p_spec["with_images"])
        self.assertEqual(p_spec["num_images"], 4)
        self.assertTrue(p_spec["expect_vision_in_hlo"])
        self.assertEqual(p_spec["max_hbm_gib"], 85.0)
        self.assertEqual(p_spec["overrides"]["scan_layers"], want_scan)
        self.assertEqual(p_spec["overrides"]["max_target_length"], want_seq)
        self.assertEqual(p_spec["overrides"]["per_device_batch_size"], want_pdbs)

    res_mm_scan_frozen = aot_mod.run_preset(
        "tpu7x_64c_mm_scanned_fwd_frozen", cpu_mini=True, max_target_length_override=36
    )
    self.assertEqual(res_mm_scan_frozen["routing_mode"], "frozen_topk")
    self.assertTrue(res_mm_scan_frozen["frozen_topk_hlo_verified"])
    self.assertEqual(res_mm_scan_frozen["output_shape"], [int(self.cfg_scanned.global_batch_size_to_load), 36, 256])
    self.assertTrue(all(res_mm_scan_frozen["vision_hlo_markers"].values()))
    self.assertTrue(res_mm_scan_frozen["passed"])

    res_a4_frozen = aot_mod.run_preset("tpu7x_64c_mm_unscanned_fwd_frozen", cpu_mini=True, max_target_length_override=36)
    self.assertEqual(res_a4_frozen["routing_mode"], "frozen_topk")
    self.assertFalse(res_a4_frozen["scan_layers"])
    self.assertTrue(res_a4_frozen["frozen_topk_hlo_verified"])
    self.assertTrue(res_a4_frozen["passed"])

    res_a5_frozen = aot_mod.run_preset("tpu7x_64c_mm_prefill_2048_frozen", cpu_mini=True, max_target_length_override=36)
    self.assertEqual(res_a5_frozen["routing_mode"], "frozen_topk")
    self.assertTrue(res_a5_frozen["frozen_topk_hlo_verified"])
    self.assertTrue(res_a5_frozen["passed"])

    res_nat_trace = aot_mod.run_forward_aot_check(
        self.cfg_scanned,
        with_images=True,
        num_images=4,
        expect_vision_in_hlo=True,
        max_hbm_gib=85.0,
        preset_label="mm_scanned_fwd_natural_trace",
        use_cpu_mesh=True,
        routing_mode="natural_trace",
    )
    self.assertEqual(res_nat_trace["routing_mode"], "natural_trace")
    self.assertTrue(res_nat_trace["natural_trace_hlo_verified"])
    self.assertEqual(
        res_nat_trace["output_shape"],
        [
            int(self.cfg_scanned.global_batch_size_to_load),
            int(self.cfg_scanned.max_target_length),
            int(self.cfg_scanned.vocab_size),
        ],
    )
    self.assertTrue(res_nat_trace["passed"])

    res_mm_scan_double = aot_mod.run_preset(
        "tpu7x_64c_mm_scanned_fwd_double", cpu_mini=True, max_target_length_override=36
    )
    self.assertEqual(res_mm_scan_double["routing_mode"], "double_pass")
    self.assertTrue(res_mm_scan_double["passed"])
    self.assertEqual(res_mm_scan_double["frozen_pass"]["routing_mode"], "frozen_topk")
    self.assertEqual(res_mm_scan_double["natural_trace_pass"]["routing_mode"], "natural_trace")
    self.assertAlmostEqual(
        res_mm_scan_double["unshared_sum_double_pass_hbm_gib"],
        res_mm_scan_double["frozen_peak_hbm_gib"] + res_mm_scan_double["natural_trace_peak_hbm_gib"],
        places=9,
    )
    self.assertEqual(res_mm_scan_double["peak_hbm_gib"], res_mm_scan_double["shared_weights_double_pass_peak_hbm_gib"])

    res_mm_scan_frozen_b128 = aot_mod.run_preset(
        "tpu7x_64c_mm_scanned_fwd_frozen_b128", cpu_mini=True, max_target_length_override=36
    )
    self.assertTrue(res_mm_scan_frozen_b128["passed"])
    res_mm_scan_double_b128 = aot_mod.run_preset(
        "tpu7x_64c_mm_scanned_fwd_double_b128", cpu_mini=True, max_target_length_override=36
    )
    self.assertTrue(res_mm_scan_double_b128["passed"])

    with self.assertRaises(AssertionError):
      aot_mod.run_preset(
          "tpu7x_64c_mm_scanned_fwd_double",
          cpu_mini=True,
          max_target_length_override=36,
          max_hbm_gib_override=1e-9,
      )
    with self.assertRaises(ValueError):
      aot_mod.run_forward_aot_check(
          self.cfg_scanned,
          with_images=True,
          use_cpu_mesh=True,
          routing_mode="invalid_mode",
      )

  @pytest.mark.scheduled_only
  def test_aot_train_subbatch_and_vision_hlo_semantics(self) -> None:
    """Tests `_check_vision_hlo` marker semantics and `run_train_aot_check` with `per_device_batch_size < 1.0`."""
    aot_mod = _load_aot_check_module()
    check_vision_hlo = aot_mod._check_vision_hlo  # pylint: disable=protected-access
    self.assertEqual(aot_mod.VISION_MODULE_MARKERS, ("vision_encoder",))
    self.assertEqual(aot_mod.VISION_COMPUTE_MARKERS, ("embed_patches", "merge_mm_embeddings"))
    self.assertEqual(
        aot_mod.VISION_HLO_MARKERS,
        ("vision_encoder", "embed_patches", "merge_mm_embeddings"),
    )

    # 1a. expect_vision_in_hlo=True: requires all 3 markers.
    full_hlo = "HloModule m %p = vision_encoder %c1 = embed_patches %c2 = merge_mm_embeddings"
    res_true = check_vision_hlo(full_hlo, expect_vision_in_hlo=True, use_multimodal=True)
    self.assertEqual(
        res_true,
        {"vision_encoder": True, "embed_patches": True, "merge_mm_embeddings": True},
    )
    for missing_marker in aot_mod.VISION_HLO_MARKERS:
      partial_hlo = full_hlo.replace(missing_marker, "other_symbol")
      with self.assertRaisesRegex(AssertionError, missing_marker):
        check_vision_hlo(partial_hlo, expect_vision_in_hlo=True, use_multimodal=True)

    # 1b. expect_vision_in_hlo=False, use_multimodal=True (text-only SFT SGD case):
    # vision_encoder parameter marker is allowed when compute markers are absent.
    a7_hlo = "HloModule train_step %arg_state_params_vision_encoder_w = f32[16,16] parameter(0)"
    res_a7 = check_vision_hlo(a7_hlo, expect_vision_in_hlo=False, use_multimodal=True)
    self.assertEqual(
        res_a7,
        {"vision_encoder": True, "embed_patches": False, "merge_mm_embeddings": False},
    )
    for leaked_compute in aot_mod.VISION_COMPUTE_MARKERS:
      with self.assertRaisesRegex(AssertionError, leaked_compute):
        check_vision_hlo(
            f"{a7_hlo} {leaked_compute}",
            expect_vision_in_hlo=False,
            use_multimodal=True,
        )

    # 1c. expect_vision_in_hlo=False, use_multimodal=False (or default):
    # vision_encoder marker must be absent.
    res_text_only = check_vision_hlo(
        "HloModule text_only %arg0 = f32[16,16] parameter(0)",
        expect_vision_in_hlo=False,
        use_multimodal=False,
    )
    self.assertFalse(any(res_text_only.values()))
    with self.assertRaisesRegex(AssertionError, "use_multimodal=False"):
      check_vision_hlo(a7_hlo, expect_vision_in_hlo=False, use_multimodal=False)
    with self.assertRaisesRegex(AssertionError, "use_multimodal=False"):
      check_vision_hlo(a7_hlo, expect_vision_in_hlo=False)

    # 2. run_train_aot_check on 4-device CPU mini-twin with per_device_batch_size=0.5
    # (global_batch_size_to_load=4, micro_batch_size_to_train_on=2, partitioned across 4 devices).
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 host CPU devices for sub-batch AOT check, got {jax.device_count()}.")
    train_cfg = mm_testing.mini_vision_maxtext_config(
        vocab_size=256,
        ds41_image_token_id=200,
        use_multimodal=True,
        scan_layers=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        dtype_mm="bfloat16",
        matmul_precision="default",
        remat_policy="full",
        ds41_activation_quant=False,
        per_device_batch_size=0.5,
        max_target_length=36,
        freeze_vision_encoder_params=True,
        max_num_images_per_example=1,
        opt_type="sgd",
        tokenizer_path=mm_testing.OFFLINE_TOKENIZER_PATH,
        ds41_engram_compressed_vocab_size=0,
    )
    self.assertEqual(int(train_cfg.global_batch_size_to_load), 4)
    self.assertEqual(int(train_cfg.micro_batch_size_to_train_on), 2)

    # 2a. Multimodal train step with images (multimodal train sub-batch case).
    res_train_mm = aot_mod.run_train_aot_check(
        train_cfg,
        with_images=True,
        expect_vision_in_hlo=True,
        max_hbm_gib=85.0,
        use_cpu_mesh=True,
    )
    self.assertEqual(res_train_mm["mode"], "train")
    self.assertTrue(res_train_mm["with_images"])
    self.assertTrue(res_train_mm["use_multimodal"])
    self.assertEqual(
        res_train_mm["vision_hlo_markers"],
        {"vision_encoder": True, "embed_patches": True, "merge_mm_embeddings": True},
    )
    self.assertLessEqual(res_train_mm["peak_hbm_gib"], 85.0)
    with self.assertRaisesRegex(AssertionError, "compute_present"):
      aot_mod.run_train_aot_check(
          train_cfg,
          with_images=True,
          expect_vision_in_hlo=False,
          max_hbm_gib=85.0,
          use_cpu_mesh=True,
      )

    # 2b. Multimodal train step without images (text-only SFT SGD case).
    res_train_text = aot_mod.run_train_aot_check(
        train_cfg,
        with_images=False,
        expect_vision_in_hlo=False,
        max_hbm_gib=85.0,
        use_cpu_mesh=True,
    )
    self.assertEqual(res_train_text["mode"], "train")
    self.assertFalse(res_train_text["with_images"])
    self.assertTrue(res_train_text["use_multimodal"])
    self.assertTrue(res_train_text["vision_hlo_markers"]["vision_encoder"])
    self.assertFalse(res_train_text["vision_hlo_markers"]["embed_patches"])
    self.assertFalse(res_train_text["vision_hlo_markers"]["merge_mm_embeddings"])
    self.assertLessEqual(res_train_text["peak_hbm_gib"], 85.0)
    with self.assertRaisesRegex(AssertionError, "missing"):
      aot_mod.run_train_aot_check(
          train_cfg,
          with_images=False,
          expect_vision_in_hlo=True,
          max_hbm_gib=85.0,
          use_cpu_mesh=True,
      )

  def test_aot_extract_memory_stats_and_batch_preset_dispatch(self) -> None:
    """Verifies `_extract_memory_stats` XLA peak telemetry and `all_e2e_presets` batch dispatch without SHA pins."""
    aot_check_path = (_REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/aot_check.py").as_posix()
    spec = importlib.util.spec_from_file_location("ds41_aot_check_batch_unit", aot_check_path)
    self.assertIsNotNone(spec)
    assert spec is not None and spec.loader is not None
    aot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aot_mod)

    gib_bytes = 1024**3
    compiled_with_peak = types.SimpleNamespace(
        memory_analysis=lambda: types.SimpleNamespace(
            temp_size_in_bytes=60 * gib_bytes,
            argument_size_in_bytes=20 * gib_bytes,
            output_size_in_bytes=20 * gib_bytes,
            alias_size_in_bytes=20 * gib_bytes,
            generated_code_size_in_bytes=1 * gib_bytes,
            peak_memory_in_bytes=78 * gib_bytes,
        )
    )
    stats_with_peak = aot_mod._extract_memory_stats(  # pylint: disable=protected-access
        compiled_with_peak,
        max_hbm_gib=85.0,
        use_heap_compile_gate=False,
    )
    self.assertEqual(stats_with_peak["gate_mode"], "naive_sum_budget")
    self.assertTrue(stats_with_peak["passed"])
    self.assertAlmostEqual(stats_with_peak["naive_sum_hbm_gib"], 80.0, places=6)
    self.assertEqual(stats_with_peak["xla_peak_memory_in_bytes"], 78 * gib_bytes)
    self.assertAlmostEqual(stats_with_peak["xla_peak_hbm_gib"], 78.0, places=6)

    orig_run_preset = aot_mod.run_preset
    expected_heap_gib = 38067503936 / float(1024**3)

    def _mock_preset_dispatch(p: str, **kw: Any) -> dict[str, Any]:
      if p == "all_e2e_presets":
        return orig_run_preset(p, **kw)
      return {
          "preset": p,
          "compile_succeeded": True,
          "passed": True,
          "argument_size_in_bytes": 38067465024,
          "output_size_in_bytes": 38063870976,
          "alias_size_in_bytes": 38063832064,
          "non_aliased_io_hbm_gib": expected_heap_gib,
          "temp_hbm_gib": 27.148749,
          "naive_sum_hbm_gib": 62.601875,
          "peak_hbm_gib": 62.601875,
          "max_hbm_gib": 85.0,
      }

    with mock.patch.object(aot_mod, "run_preset", side_effect=_mock_preset_dispatch):
      e2e_batch_out = aot_mod.run_preset("all_e2e_presets")
    self.assertTrue(e2e_batch_out["passed"])
    self.assertNotIn("git_commit_sha", e2e_batch_out)
    self.assertIn("tpu7x_64c_mm_train_adamw", e2e_batch_out["results"])
    self.assertAlmostEqual(
        e2e_batch_out["results"]["tpu7x_64c_mm_train_adamw"]["non_aliased_io_hbm_gib"],
        expected_heap_gib,
        places=6,
    )

  @pytest.mark.scheduled_only
  def test_aot_check_forward_and_train_mm_cp_gt_num_images(self) -> None:
    """Proves forward and train AOT compile cleanly when ici_context_parallelism > max_num_images_per_example."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host CPU devices to exercise context_parallelism=4 > num_images=1.")

    mm_testing_mod = mm_testing

    spec = importlib.util.spec_from_file_location(
        "ds41_aot_check_reg",
        _REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/aot_check.py",
    )
    self.assertIsNotNone(spec)
    self.assertIsNotNone(spec.loader)
    aot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aot_mod)

    cfg = mm_testing_mod.mini_vision_maxtext_config(
        grid=(4, 4),
        run_name="test_ds41_aot_cp_gt_images",
        tokenizer_path=mm_testing_mod.OFFLINE_TOKENIZER_PATH,
        dataset_type="tfds",
        max_num_images_per_example=1,
        ds41_vision_downsample_ratio=2,
        ds41_image_token_id=200,
        ds41_engram_compressed_vocab_size=0,
        vocab_size=256,
        patch_size_for_vit=4,
        hidden_size_for_vit=32,
        num_attention_heads_for_vit=2,
        intermediate_size_for_vit=64,
        num_hidden_layers_for_vit=1,
        scan_layers=False,
        per_device_batch_size=1.0,
        max_target_length=32,
        ici_context_parallelism=4,
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
    )
    res_fwd = aot_mod.run_forward_aot_check(
        cfg,
        with_images=True,
        num_images=1,
        expect_vision_in_hlo=True,
        max_hbm_gib=85.0,
        use_cpu_mesh=True,
        routing_mode="natural",
    )
    self.assertTrue(res_fwd["passed"])

    res_train = aot_mod.run_train_aot_check(
        cfg,
        with_images=True,
        expect_vision_in_hlo=True,
        max_hbm_gib=85.0,
        use_cpu_mesh=True,
    )
    self.assertTrue(res_train["passed"])

  def test_aot_check_tokenizer_path_cli_env_and_offline_engram_init(self) -> None:
    """Verifies aot_check --tokenizer_path, TOKENIZER_PATH fallback, non-clobbering overrides, and offline Engram init."""
    mm_testing_mod = mm_testing

    aot_path = (_REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/aot_check.py").as_posix()
    spec = importlib.util.spec_from_file_location("ds41_aot_check_tok_unit", aot_path)
    self.assertIsNotNone(spec)
    assert spec is not None and spec.loader is not None
    aot_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aot_mod)

    local_tok = mm_testing_mod.OFFLINE_TOKENIZER_PATH
    captured_cfgs: list[Any] = []

    def _fake_fwd(cfg: Any, **_kw: Any) -> dict[str, Any]:
      captured_cfgs.append(cfg)
      return {
          "preset": "tpu7x_64c_mm_scanned_fwd",
          "mode": "forward",
          "compile_succeeded": True,
          "passed": True,
          "temp_hbm_gib": 1.0,
          "non_aliased_io_hbm_gib": 1.0,
          "naive_sum_hbm_gib": 2.0,
          "clamped_heap_cap_gib": 2.0,
          "tpu7x_heap_limit_gib": 85.0,
      }

    def _fake_train(cfg: Any, **_kw: Any) -> dict[str, Any]:
      captured_cfgs.append(cfg)
      return {
          "preset": "tpu7x_64c_mm_bench_min_remat",
          "mode": "train",
          "with_images": True,
          "use_multimodal": True,
          "compile_topology": "tpu7x-128",
          "remat_policy": "minimal",
          "max_hbm_gib": 94.74,
          "remat_fallback_hbm_gib": 85.0,
          "gate_mode": "tpu7x_heap_compile",
          "tpu7x_heap_limit_gib": 94.74,
          "clamped_heap_cap_gib": 2.0,
          "temp_hbm_gib": 1.0,
          "non_aliased_io_hbm_gib": 1.0,
          "naive_sum_hbm_gib": 2.0,
          "compile_succeeded": True,
          "passed": True,
      }

    # 1. Explicit --tokenizer_path CLI arg threads tokenizer_type="huggingface" and tokenizer_path through run_preset.
    with (
        mock.patch.dict(os.environ, {"TOKENIZER_PATH": ""}, clear=False),
        mock.patch.object(aot_mod, "run_forward_aot_check", side_effect=_fake_fwd),
    ):
      rc = aot_mod.main(["--preset=tpu7x_64c_mm_scanned_fwd", f"--tokenizer_path={local_tok}"])
      self.assertEqual(rc, 0)
    self.assertEqual(captured_cfgs[-1].tokenizer_type.value, "huggingface")
    self.assertEqual(captured_cfgs[-1].tokenizer_path, local_tok)

    # 2. Omitting --tokenizer_path falls back to TOKENIZER_PATH env var (including batch presets).
    with (
        mock.patch.dict(os.environ, {"TOKENIZER_PATH": local_tok}, clear=False),
        mock.patch.object(aot_mod, "run_train_aot_check", side_effect=_fake_train),
    ):
      rc_batch = aot_mod.main(["--preset=all_64c_bench_presets"])
      self.assertEqual(rc_batch, 0)
    self.assertEqual(captured_cfgs[-1].tokenizer_type.value, "huggingface")
    self.assertEqual(captured_cfgs[-1].tokenizer_path, local_tok)

    # 3. Unset/empty leaves defaults untouched (749B default resolves to deepseek-ai/DeepSeek-V4.1-Flash),
    # and explicit caller override in `overrides` is never clobbered.
    clean_env = dict(os.environ)
    clean_env.pop("TOKENIZER_PATH", None)
    with mock.patch.dict(os.environ, clean_env, clear=True):
      cfg_default = aot_mod._build_config_from_overrides(  # pylint: disable=protected-access
          aot_mod.get_preset_spec("tpu7x_64c_mm_scanned_fwd")["overrides"],
          cpu_mini=False,
      )
      self.assertEqual(cfg_default.tokenizer_path, "deepseek-ai/DeepSeek-V4.1-Flash")

    with mock.patch.dict(os.environ, {"TOKENIZER_PATH": "/tmp/should_not_clobber"}, clear=False):
      explicit_overrides = dict(aot_mod.get_preset_spec("tpu7x_64c_mm_scanned_fwd")["overrides"])
      explicit_overrides["tokenizer_path"] = local_tok
      explicit_overrides["tokenizer_type"] = "sentencepiece"
      cfg_explicit = aot_mod._build_config_from_overrides(  # pylint: disable=protected-access
          explicit_overrides,
          cpu_mini=False,
          tokenizer_path="/tmp/cli_should_not_clobber",
      )
      self.assertEqual(cfg_explicit.tokenizer_path, local_tok)
      self.assertEqual(cfg_explicit.tokenizer_type.value, "sentencepiece")

    # 4. Cold-cache HF_HUB_OFFLINE=1 subprocess test: fails closed with OSError when unset, succeeds with --tokenizer_path.
    with tempfile.TemporaryDirectory(prefix="ds41_aot_cold_hf_") as cold_cache:
      sub_env = dict(os.environ)
      sub_env.pop("TOKENIZER_PATH", None)
      sub_env["HF_HOME"] = cold_cache
      sub_env["HF_HUB_CACHE"] = cold_cache
      sub_env["TRANSFORMERS_CACHE"] = cold_cache
      sub_env["HF_HUB_OFFLINE"] = "1"
      sub_env["TRANSFORMERS_OFFLINE"] = "1"
      sub_env["PYTHONPATH"] = f"{(_REPO_ROOT / 'src').as_posix()}:{_REPO_ROOT.as_posix()}"

      probe_code = (
          "import importlib.util\n"
          "import sys\n"
          "from maxtext.models import deepseek41\n"
          "aot_path, mode_tok = sys.argv[1], sys.argv[2]\n"
          "spec = importlib.util.spec_from_file_location('ds41_aot_sub', aot_path)\n"
          "aot_mod = importlib.util.module_from_spec(spec)\n"
          "spec.loader.exec_module(aot_mod)\n"
          "overrides = dict(aot_mod.get_preset_spec('tpu7x_64c_mm_scanned_fwd')['overrides'])\n"
          "if mode_tok != '__UNSET__':\n"
          "  overrides['ds41_engram_compressed_vocab_size'] = 0\n"
          "  cfg = aot_mod._build_config_from_overrides(overrides, cpu_mini=False, tokenizer_path=mode_tok)\n"
          "else:\n"
          "  cfg = aot_mod._build_config_from_overrides(overrides, cpu_mini=False)\n"
          "tmap, compressed_vocab = deepseek41.compressed_token_map(cfg)\n"
          "print(f'OK:{tmap.shape[0]}:{compressed_vocab}:{cfg.tokenizer_type.value}:{cfg.tokenizer_path}')\n"
      )
      fail_proc = subprocess.run(
          [sys.executable, "-c", probe_code, aot_path, "__UNSET__"],
          env=sub_env,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertNotEqual(fail_proc.returncode, 0)
      self.assertIn("OSError", fail_proc.stderr)

      ok_proc = subprocess.run(
          [sys.executable, "-c", probe_code, aot_path, local_tok],
          env=sub_env,
          capture_output=True,
          text=True,
          check=False,
      )
      self.assertEqual(ok_proc.returncode, 0, msg=f"{ok_proc.stdout}\n{ok_proc.stderr}")
      self.assertIn(f":huggingface:{local_tok}", ok_proc.stdout)

  def test_deepseek41_block_len1_scan_remat_matches_unrematted_loss_and_grads(self) -> None:
    """Verifies `DeepSeek41Block` `_run_deepseek4_layer_remat` matches unrematted and inline `nnx.remat` loss and grads."""
    if not HAS_TORCH:
      self.skipTest("torch required for mini_vision_maxtext_config")
    fp32_parity_rtol = 1.0e-5
    seq_len = 32
    with tempfile.TemporaryDirectory(prefix="ds41_unit_remat_scan_") as tmp_dir:
      ckpt_dir = os.path.join(tmp_dir, "mini_safetensors")
      args = multimodal.mini_model_args()
      ref_mm = multimodal.build_multimodal_model(args, tokenizer=mm_testing.get_reference_tokenizer())
      multimodal.init_mini_reference(ref_mm, seed=91)
      offset = torch.tensor([-0.35, 0.35, -0.20, 0.20], dtype=torch.float32)
      with torch.no_grad():
        for layer in ref_mm.layers:
          layer.ffn.gate.bias_vl.copy_(layer.ffn.gate.bias + offset)
      mm_testing.write_mini_safetensors_checkpoint(ckpt_dir, ref_mm, param_dtype=torch.float32)
      del ref_mm

      cfg = mm_testing.mini_vision_maxtext_config(
          grid=multimodal.MINI_GRID_PADDED,
          run_name="unit_test_remat_scan",
          save_checkpoint_on_completion=False,
          load_parameters_path=ckpt_dir,
          source_checkpoint_layout="safetensors_dynamic",
          dataset_type="synthetic",
          per_device_batch_size=1.0,
          max_target_length=seq_len,
          ici_fsdp_parallelism=1,
          ici_data_parallelism=-1,
          ici_expert_parallelism=1,
          ici_tensor_parallelism=1,
          scan_layers=True,
          remat_policy="full",
          use_multimodal=True,
          load_balance_loss_weight=0.001,
          dtype="float32",
          weight_dtype="float32",
          matmul_precision="highest",
          float32_logits=True,
          float32_gate_logits=True,
      )
      cfg_unremat = mm_testing.mini_vision_maxtext_config(
          grid=multimodal.MINI_GRID_PADDED,
          run_name="unit_test_remat_scan_unremat",
          save_checkpoint_on_completion=False,
          load_parameters_path=ckpt_dir,
          source_checkpoint_layout="safetensors_dynamic",
          dataset_type="synthetic",
          per_device_batch_size=1.0,
          max_target_length=seq_len,
          ici_fsdp_parallelism=1,
          ici_data_parallelism=-1,
          ici_expert_parallelism=1,
          ici_tensor_parallelism=1,
          scan_layers=True,
          remat_policy="none",
          use_multimodal=True,
          load_balance_loss_weight=0.001,
          dtype="float32",
          weight_dtype="float32",
          matmul_precision="highest",
          float32_logits=True,
          float32_gate_logits=True,
      )
      # Geometry contract: seq >= 2 * topk and prefix + >=2 scanned blocks + suffix.
      self.assertGreaterEqual(seq_len, 2 * int(cfg.num_experts_per_tok))
      mesh = jax.sharding.Mesh(
          maxtext_utils.create_device_mesh(cfg),
          cfg.mesh_axes,
      )
      model = model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
      segments = deepseek41.build_segments(cfg)
      self.assertGreaterEqual(len(segments), 4)
      self.assertEqual(segments[0].repeats, 1)
      self.assertGreaterEqual(segments[2].repeats, 2)
      self.assertEqual(segments[3].repeats, 1)
      segment_blocks = [getattr(model.decoder, f"segments_{k}") for k in range(len(segments))]
      for blk in segment_blocks:
        self.assertIsInstance(blk, deepseek41.DeepSeek41Block)
        self.assertEqual(blk.config.remat_policy, "full")

      bsz = int(cfg.global_batch_size_to_train_on)
      n_h, n_w = cfg.ds41_vision_grid
      num_patches = n_h * n_w
      patch_dim = int(cfg.patch_size_for_vit) * int(cfg.patch_size_for_vit) * 3
      r = int(cfg.ds41_vision_downsample_ratio)
      grid_h = math.ceil(n_h / r)
      grid_w = math.ceil(n_w / r)
      num_img_tokens = 1 + grid_h * (grid_w + 1) + 1
      img_tok_id = int(cfg.ds41_image_token_id)

      rng = np.random.default_rng(1000)
      tokens_np = rng.integers(10, 500, size=(bsz, seq_len), dtype=np.int32)
      tokens_np[:, 4 : 4 + num_img_tokens] = img_tok_id
      tokens = jnp.asarray(tokens_np)
      positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
      segment_ids = jnp.ones((bsz, seq_len), dtype=jnp.int32)
      targets = jnp.asarray(rng.integers(10, 500, size=(bsz, seq_len), dtype=np.int32))
      target_mask_np = np.ones((bsz, seq_len), dtype=np.float32)
      target_mask_np[:, 4 : 4 + num_img_tokens] = 0.0
      target_mask = jnp.asarray(target_mask_np)
      images = jnp.asarray(rng.standard_normal((bsz, 1, num_patches, patch_dim)).astype(np.float32) * 0.2)

      def _eval_model_loss_and_grads(mdl_in: Any) -> tuple[float, float, dict[str, np.ndarray]]:
        gdef, params_init, rest_init = nnx.split(mdl_in, nnx.Param, ...)

        def _loss_fn(p: Any, r_state: Any) -> tuple[jax.Array, jax.Array]:
          m = nnx.merge(gdef, p, r_state, copy=True)
          logits = m(
              decoder_input_tokens=tokens,
              decoder_positions=positions,
              decoder_segment_ids=segment_ids,
              encoder_images=images,
              enable_dropout=False,
              model_mode=MODEL_MODE_TRAIN,
          )
          log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
          token_ll = jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
          denom = jnp.maximum(jnp.sum(target_mask), 1.0)
          nll = -jnp.sum(token_ll * target_mask) / denom
          _, _, other_st = nnx.split(m, nnx.Param, ...)
          lb_vals = maxtext_utils.collect_intermediates_by_suffix(nnx.to_pure_dict(other_st), "moe_lb_loss")
          if not lb_vals:
            raise RuntimeError("No moe_lb_loss sown intermediates found in model state!")
          lb_loss = jnp.mean(jnp.concatenate(lb_vals))
          total_loss = nll + lb_loss
          return total_loss, lb_loss

        with jax.default_matmul_precision("highest"), jax.set_mesh(mesh):
          (loss_val, lb_val), grads = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))(params_init, rest_init)
        grad_leaves: dict[str, np.ndarray] = {}
        for path, val in nnx.to_flat_state(grads):
          key = "/".join(str(k) for k in path)
          grad_leaves[key] = np.asarray(jax.device_get(val), dtype=np.float32)
        return float(loss_val), float(lb_val), grad_leaves

      def _assert_all_leaves_e8_fp32(
          grads_a: dict[str, np.ndarray],
          grads_ref: dict[str, np.ndarray],
          tag: str,
      ) -> None:
        self.assertEqual(set(grads_a.keys()), set(grads_ref.keys()))
        for k, ga in grads_a.items():
          gb = grads_ref[k]
          diff = np.abs(ga.astype(np.float64) - gb.astype(np.float64))
          max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
          ref_inf = float(np.max(np.abs(gb.astype(np.float64)))) if gb.size > 0 else 0.0
          atol = fp32_parity_rtol * max(1.0, ref_inf)
          self.assertLessEqual(max_diff, atol, msg=f"{tag} leaf {k}: max_abs_diff={max_diff} > atol={atol}")
          frob_diff = float(np.linalg.norm(diff.ravel()))
          frob_ref = float(np.linalg.norm(gb.astype(np.float64).ravel()))
          frob_tol = fp32_parity_rtol * max(1.0, frob_ref)
          self.assertLessEqual(frob_diff, frob_tol, msg=f"{tag} leaf {k}: frob_diff={frob_diff} > frob_tol={frob_tol}")

      # 1. Run with `deepseek4._run_deepseek4_layer_remat` (`apply_internal_remat=True`).
      loss_remat, lb_remat, grads_remat = _eval_model_loss_and_grads(model)
      self.assertGreater(lb_remat, 0.0)
      self.assertGreater(len(grads_remat), 200)

      # 2. Run with `remat_policy="none"` (unrematted inside every `DeepSeek41Block`).
      model_unremat = model_creation_utils.from_pretrained(cfg_unremat, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
      loss_unremat, lb_unremat, grads_unremat = _eval_model_loss_and_grads(model_unremat)

      self.assertAlmostEqual(loss_remat, loss_unremat, delta=fp32_parity_rtol * max(1.0, abs(loss_unremat)))
      self.assertAlmostEqual(lb_remat, lb_unremat, delta=fp32_parity_rtol * max(1.0, abs(lb_unremat)))
      _assert_all_leaves_e8_fp32(grads_remat, grads_unremat, "unrematted")

      # 3. Run with inline `nnx.remat` matching `DeepSeek41Block` layer call contract.
      def _inline_nnx_remat_run_layer(  # pylint: disable=too-many-positional-arguments,unused-argument
          layer: Any,
          y: Any,
          *,
          carry_in_xs: bool = False,
          config: Any = None,
          policy: Any = None,
          prevent_cse: Any = None,
          decoder_positions: jax.Array,
          decoder_input_tokens: jax.Array,
          decoder_segment_ids: jax.Array | None = None,
          image_mask: jax.Array | None = None,
      ) -> dict[str, Any]:
        del carry_in_xs, config

        def body(  # pylint: disable=too-many-positional-arguments
            mdl: Any, c: Any, pos: Any, tok: Any, seg_ids: Any, img_mask: Any
        ) -> dict[str, Any]:
          if img_mask is not None:
            return mdl(c, pos, tok, decoder_segment_ids=seg_ids, image_mask=img_mask)
          return mdl(c, pos, tok, decoder_segment_ids=seg_ids)

        return nnx.remat(body, policy=policy, prevent_cse=prevent_cse)(
            layer, y, decoder_positions, decoder_input_tokens, decoder_segment_ids, image_mask
        )

      with mock.patch.object(deepseek4, "_run_deepseek4_layer_remat", _inline_nnx_remat_run_layer):
        loss_inline, lb_inline, grads_inline = _eval_model_loss_and_grads(model)
      self.assertAlmostEqual(loss_remat, loss_inline, delta=fp32_parity_rtol * max(1.0, abs(loss_inline)))
      self.assertAlmostEqual(lb_remat, lb_inline, delta=fp32_parity_rtol * max(1.0, abs(lb_inline)))
      _assert_all_leaves_e8_fp32(grads_remat, grads_inline, "inline_nnx_remat")

      # 4. Negative control: perturbing a scanned-block parameter must break parity.
      gdef_p, params_p, rest_p = nnx.split(model, nnx.Param, ...)
      perturbed_model = nnx.merge(gdef_p, params_p, rest_p, copy=True)
      orig_w = perturbed_model.decoder.segments_2.layers_0.pre_self_attention_layer_norm.scale[...]
      perturbed_model.decoder.segments_2.layers_0.pre_self_attention_layer_norm.scale[...] = orig_w + 0.25
      loss_pert, _, grads_pert = _eval_model_loss_and_grads(perturbed_model)
      max_pert_grad_diff = max(float(np.max(np.abs(g_rem - grads_pert[k]))) for k, g_rem in grads_remat.items())
      self.assertGreater(abs(loss_remat - loss_pert) + max_pert_grad_diff, 1.0e-3)

  @pytest.mark.scheduled_only
  def test_moe_dropless_fallback_combinations_cpu_and_negative_control(self) -> None:
    """Verifies RoutedMoE with moe_dropless_fallback='layer' on 4 CPU devices across all 8 combinations."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Test requires at least 4 devices, got {len(devices)}")

    def fake_ra2a(operand, output, input_offsets, send_sizes, *args, **_):
      output_offsets = args[0]
      rows = jnp.arange(output.shape[0])[:, None]
      for i in range(input_offsets.shape[0]):
        in_idx = jnp.clip(rows[:, 0] - output_offsets[i] + input_offsets[i], 0, operand.shape[0] - 1)
        mask = (rows >= output_offsets[i]) & (rows < output_offsets[i] + send_sizes[i])
        output = jnp.where(mask, operand[in_idx], output)
      return output

    combos = list(
        itertools.product(
            [False, True],  # use_ring_of_experts
            [False, True],  # log_required_ragged_buffer_factor
            [1, 2],  # num_moe_token_chunks
        )
    )

    with mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=fake_ra2a):
      for use_roe, log_rbf, chunks in combos:
        for test_mode in ("overflow", "no_overflow"):
          rbf = 0.25 if test_mode == "overflow" else 4.0
          cfg = pyconfig.initialize(
              [None, get_test_config_path()],
              run_name=f"moe_comb_{use_roe}_{log_rbf}_{chunks}_{test_mode}",
              enable_checkpointing=False,
              model_name="mixtral-8x7b",
              override_model_config=True,
              base_emb_dim=128,
              base_mlp_dim=64,
              base_moe_mlp_dim=64,
              dtype="bfloat16",
              megablox=True,
              sparse_matmul=True,
              per_device_batch_size=2,
              ici_expert_parallelism=2,
              ici_fsdp_parallelism=2,
              use_ring_of_experts=use_roe,
              num_moe_token_chunks=chunks,
              max_target_length=16,
              float32_gate_logits=True,
              use_ragged_sort=True,
              ragged_buffer_factor=rbf,
              moe_dropless_fallback="layer",
              log_required_ragged_buffer_factor=log_rbf,
              log_moe_dropped_frac=log_rbf,
          )

          mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg, devices[:4]), cfg.mesh_axes)

          model = linen_wrappers.to_linen(
              moe.RoutedMoE,
              name="MoeBlock",
              config=cfg,
              num_experts=cfg.num_experts,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=cfg.mlp_dim,
              dtype=cfg.dtype,
              force_dropless=False,
          )

          key = jax.random.PRNGKey(42)
          x = jax.random.normal(key, (4, 16, cfg.emb_dim), dtype=jnp.bfloat16)

          with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
            vars_init = model.init({"params": key, "dropout": key}, x)

            def loss_fn(p, cur_model=model, cur_x=x):
              (out, lb_loss, _), mutated = cur_model.apply({"params": p}, cur_x, mutable=["intermediates"])
              loss = jnp.mean(out.astype(jnp.float32) ** 2)
              return loss + (lb_loss.astype(jnp.float32) if lb_loss is not None else 0.0), (out, mutated)

            (loss, (_, mutated)), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(vars_init["params"])
            self.assertTrue(jnp.isfinite(loss), f"Loss is non-finite: {loss}")
            for leaf in jax.tree_util.tree_leaves(grads):
              self.assertTrue(jnp.all(jnp.isfinite(leaf)), "Gradient leaf contains non-finite values.")

            dropped_fracs = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_dropped_frac")
            if not log_rbf:
              self.assertEqual(len(dropped_fracs), 0)
            else:
              self.assertGreater(len(dropped_fracs), 0)
              for df in dropped_fracs:
                self.assertEqual(df.shape, (1,))
                self.assertEqual(df.dtype, jnp.float32)
                self.assertTrue(jnp.all(jnp.isfinite(df)))

  @pytest.mark.scheduled_only
  def test_moe_dropped_frac_truncation_exact_ratio_cpu(self) -> None:
    """Verifies real dropped_frac matches exact analytical ratio under concentrated routing truncation."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Test requires at least 4 devices, got {len(devices)}")

    def fake_ra2a(operand, output, input_offsets, send_sizes, *args, **_):
      output_offsets = args[0]
      rows = jnp.arange(output.shape[0])[:, None]
      for i in range(input_offsets.shape[0]):
        in_idx = jnp.clip(rows[:, 0] - output_offsets[i] + input_offsets[i], 0, operand.shape[0] - 1)
        mask = (rows >= output_offsets[i]) & (rows < output_offsets[i] + send_sizes[i])
        output = jnp.where(mask, operand[in_idx], output)
      return output

    cases = [
        ("fsdp", True, False),
        ("fsdp", False, False),
        ("data", True, False),
        ("data", False, False),
        ("fsdp", False, True),
    ]

    with mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=fake_ra2a):
      for mesh_type, use_roe, check_vma in cases:
        extra_parallelism = {
            "ici_fsdp_parallelism": 2 if mesh_type == "fsdp" else 1,
            "ici_data_parallelism": 2 if mesh_type == "data" else 1,
            "ici_expert_parallelism": 2,
        }
        cfg = pyconfig.initialize(
            [None, get_test_config_path()],
            run_name=f"moe_skewed_{mesh_type}_{use_roe}_{check_vma}",
            enable_checkpointing=False,
            model_name="mixtral-8x7b",
            override_model_config=True,
            base_emb_dim=128,
            base_mlp_dim=64,
            base_moe_mlp_dim=64,
            dtype="bfloat16",
            megablox=not check_vma,
            sparse_matmul=True,
            per_device_batch_size=2,
            use_ring_of_experts=use_roe,
            num_moe_token_chunks=1,
            max_target_length=16,
            float32_gate_logits=True,
            use_ragged_sort=not check_vma,
            ragged_buffer_factor=0.25,
            moe_dropless_fallback="none",
            log_required_ragged_buffer_factor=use_roe,
            log_moe_dropped_frac=True,
            check_vma=check_vma,
            **extra_parallelism,
        )

        mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg, devices[:4]), cfg.mesh_axes)

        model = linen_wrappers.to_linen(
            moe.RoutedMoE,
            name="MoeBlock",
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg.mlp_dim,
            dtype=cfg.dtype,
            force_dropless=False,
        )

        key = jax.random.PRNGKey(42)
        b, s = 4, 16
        k = cfg.num_experts_per_tok
        x = jax.random.normal(key, (b, s, cfg.emb_dim), dtype=jnp.bfloat16)

        # Force all tokens to route to expert 0 (and expert 1 if k > 1), both on shard 0
        forced_experts = jnp.zeros((b, s, k), dtype=jnp.int32)
        if k > 1:
          forced_experts = forced_experts.at[:, :, 1].set(1)

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          vars_init = model.init({"params": key, "dropout": key}, x)
          _, mutated = model.apply(
              {"params": vars_init["params"]},
              x,
              forced_routed_experts=forced_experts,
              mutable=["intermediates"],
          )

          dropped_fracs = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_dropped_frac")
          self.assertGreater(len(dropped_fracs), 0)
          for df in dropped_fracs:
            self.assertEqual(df.shape, (1,))
            self.assertEqual(df.dtype, jnp.float32)
            self.assertAlmostEqual(float(df[0]), 0.875, places=5)

  def test_mm_routed_moe_random_routing_false_vs_true(self) -> None:
    """Proves MM RoutedMoE with bias updates lowers cleanly with use_random_routing=False and rejects True."""
    if jax.device_count() < 2:
      self.skipTest(f"Requires >= 2 JAX devices for EP=2 random routing check, got {jax.device_count()}.")
    from maxtext.trainers.pre_train import train  # pylint: disable=import-outside-toplevel
    from maxtext.trainers.pre_train import train_compile  # pylint: disable=import-outside-toplevel
    from maxtext.utils import sharding  # pylint: disable=import-outside-toplevel

    mm_testing_mod = mm_testing

    common_kw = {
        "grid": (2, 2),
        "tokenizer_path": mm_testing_mod.OFFLINE_TOKENIZER_PATH,
        "dataset_type": "tfds",
        "max_num_images_per_example": 1,
        "ds41_vision_downsample_ratio": 2,
        "ds41_image_token_id": 200,
        "ds41_engram_compressed_vocab_size": 0,
        "vocab_size": 256,
        "patch_size_for_vit": 4,
        "hidden_size_for_vit": 32,
        "num_attention_heads_for_vit": 2,
        "intermediate_size_for_vit": 64,
        "num_hidden_layers_for_vit": 1,
        "scan_layers": False,
        "per_device_batch_size": 1.0,
        "max_target_length": 16,
        "ici_fsdp_parallelism": -1,
        "ici_data_parallelism": 1,
        "ici_expert_parallelism": 2,
        "ici_context_parallelism": 1,
        "routed_bias": True,
        "routed_bias_update_rate": 0.001,
        "use_multimodal": True,
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": False,
        "use_gmm_v2": False,
        "opt_type": "sgd",
        "num_decoder_layers": 2,
    }

    def _lower_mm_train_step(cfg_run: Any):
      mesh = maxtext_utils.get_mesh_from_config(cfg_run, jax.devices())
      shaped_train_args, shaped_train_kwargs, state_mesh_shardings, _, model = train_compile.get_shaped_inputs(
          mesh, cfg_run
      )
      data_sharding = sharding.get_input_data_sharding(cfg_run, mesh)
      shaped_batch = dict(shaped_train_args[1])
      shaped_batch["images"] = jax.ShapeDtypeStruct(
          (int(cfg_run.global_batch_size_to_load), 1, 4, 48), jnp.float32, sharding=data_sharding
      )
      shaped_batch["image_masks"] = jax.ShapeDtypeStruct(
          (int(cfg_run.global_batch_size_to_load), 1), jnp.int32, sharding=data_sharding
      )
      batch_sharding = {k: data_sharding for k in shaped_batch}
      ps, sms = sharding.maybe_update_params_sharding_with_opt(cfg_run, state_mesh_shardings)
      in_sms = sharding.build_zero1_input_state_mesh_shardings(cfg_run, sms, ps)
      fn, in_s, out_s, st, don = maxtext_utils.get_functional_train_with_signature(
          train.train_step, batch_sharding, in_sms, model, cfg_run, ps
      )
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_run.logical_axis_rules):
        return jax.jit(fn, in_shardings=in_s, out_shardings=out_s, static_argnums=st, donate_argnums=don).lower(
            shaped_train_args[0], shaped_batch, **shaped_train_kwargs
        )

    cfg_ok = mm_testing_mod.mini_vision_maxtext_config(
        run_name="test_ds41_mm_rr_false",
        use_random_routing=False,
        **common_kw,
    )
    self.assertIsNotNone(_lower_mm_train_step(cfg_ok))

    cfg_bad = mm_testing_mod.mini_vision_maxtext_config(
        run_name="test_ds41_mm_rr_true",
        use_random_routing=True,
        **common_kw,
    )
    with self.assertRaisesRegex(ValueError, "use_random_routing=True does not support multimodal image_mask"):
      _lower_mm_train_step(cfg_bad)

  def test_aot_check_simplified_without_empirical_curve_fit_or_allowlist(self) -> None:
    """Verifies aot_check uses standard AOT HBM checks without empirical curve-fit constants or allowlists."""
    aot_mod = _load_aot_check_module()
    for removed in (
        "PJRT_RUNTIME_GIB_BY_TOPOLOGY",
        "VERIFIED_TPU_LOAD_OBSERVATIONS",
        "LOAD_CEILING_GIB",
        "evaluate_load_time_hbm_gate",
    ):
      self.assertFalse(hasattr(aot_mod, removed), msg=f"Brittle empirical symbol still present: {removed}")


if __name__ == "__main__":
  unittest.main()
