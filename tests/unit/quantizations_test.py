# Copyright 2023–2025 Google LLC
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

"""Tests for the quantizations"""

import dataclasses
import functools
import os.path
import sys
from typing import Any
import unittest
from unittest import mock
from absl import logging as absl_logging
from absl.testing import absltest
from absl.testing import parameterized
from aqt.jax.v2 import aqt_tensor
from aqt.jax.v2.flax import aqt_flax
from flax import nnx
from flax.nnx import traversals
import jax
from jax import lax
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR
from maxtext.kernels.megablox import ops
from maxtext.kernels.megablox import gmm
from maxtext.layers import moe
from maxtext.layers import nnx_wrappers, quantizations
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
import qwix
import qwix.pallas as qpl

_QUERY_REGEX = ".*/query"
_VALUE_REGEX = ".*/value"


class QuantTestModule(nnx.Module):
  """Test module for einsum."""

  def __init__(
      self,
      quantization: quantizations.AqtQuantization,
      data_type: Any,
      rngs: nnx.Rngs,  # pylint: disable=unused-argument
  ):
    self.quantization = quantization
    self.identity = jnp.identity(2, dtype=data_type)
    self.einsum = None
    self.dot_general = None

    if self.quantization:
      quant_dg, is_tiled, tiling_fn = None, False, None
      if isinstance(self.quantization.quant_dg, dict):
        quant_dg, is_tiled, tiling_fn = self._get_mixed_precision_cfg()
      else:
        quant_dg, is_tiled, tiling_fn = self.quantization.quant_dg, False, None
      rhs_axis_metadata_wrapper = None
      if self.quantization.quant_mode == aqt_flax.QuantMode.CONVERT:
        rhs_axis_metadata_wrapper = None
      else:
        rhs_axis_metadata_wrapper = functools.partial(
            quantizations._rhs_axis_metadata_wrapper,
            mesh_axes=(),
            is_tiled=is_tiled,
            replicate_scale=self.quantization.replicate_scale,
        )

      aqt_dg_cls = aqt_flax.AqtDotGeneral(
          quant_dg,
          rhs_quant_mode=self.quantization.quant_mode,
          lhs_freeze_mode=aqt_flax.FreezerMode.NONE,
          rhs_freeze_mode=aqt_flax.FreezerMode.CALIBRATION_AND_VALUE,
          rhs_axis_metadata_wrapper=rhs_axis_metadata_wrapper,
          use_legacy_freezer=False,
          tiling_fn=tiling_fn,
      )
      aqt_dg_cls_nnx = nnx_wrappers.ToNNX(aqt_dg_cls, rngs=nnx.Rngs(params=0))
      aqt_einsum = aqt_flax.AqtEinsum(
          cfg=quant_dg,
          rhs_quant_mode=self.quantization.quant_mode,
          lhs_freeze_mode=aqt_flax.FreezerMode.NONE,
          rhs_freeze_mode=aqt_flax.FreezerMode.CALIBRATION_AND_VALUE,
          rhs_axis_metadata_wrapper=rhs_axis_metadata_wrapper,
          use_legacy_freezer=False,
          tiling_fn=tiling_fn,
      )
      aqt_einsum_nnx = nnx_wrappers.ToNNX(aqt_einsum, rngs=nnx.Rngs(params=0))

      self.einsum = nnx.data(aqt_einsum_nnx)
      self.dot_general = nnx.data(aqt_dg_cls_nnx)
    else:
      self.einsum = jnp.einsum
      self.dot_general = lax.dot_general

  def __call__(self, inputs):
    res_einsum = self.einsum("bc,ab->ac", inputs, self.identity)
    res_dg = self.dot_general(inputs, inputs, (((), ()), ((), ())), precision=None)
    return res_einsum, res_dg


def _configure_quantization(quant_str="", quant_cfg_path="", mode_str="train", replicate_scale=False):
  config = pyconfig.initialize(
      [None, get_test_config_path()],
      enable_checkpointing=False,
      quantization=quant_str,
      quant_cfg_path=quant_cfg_path,
      replicate_quant_scale=replicate_scale,
  )
  quant = quantizations.configure_quantization(config, mode_str)
  return quant


def _apply(quant_str=""):
  rngs = nnx.Rngs(params=0)
  inputs = jnp.ones((2, 2))
  data_type = inputs.dtype
  quant = _configure_quantization(quant_str)
  test_module = QuantTestModule(quant, data_type, rngs)
  res_einsum, res_dg = test_module(inputs)
  return inputs, res_einsum, res_dg


class QuantizationTest(unittest.TestCase):
  """Tests for quantization."""

  def test_in_quant_mode(self):
    quant = _configure_quantization(quant_str="int8", mode_str="convert")
    self.assertTrue(quantizations.in_convert_mode(quant))
    self.assertFalse(quantizations.in_serve_mode(quant))

  def test_configure_quantization_is_null(self):
    for quant_mode in ["train", "serve", "convert"]:
      quant = _configure_quantization(quant_str="", mode_str=quant_mode)
      self.assertEqual(quant, None)

  def test_configure_quantization_replicate_scale(self):
    for quant_mode in ["train", "serve", "convert"]:
      quant = _configure_quantization(quant_str="int8", mode_str=quant_mode)
      self.assertEqual(quant.replicate_scale, False)

    for quant_mode in ["train", "serve", "convert"]:
      quant = _configure_quantization(quant_str="int8", mode_str=quant_mode, replicate_scale=True)
      self.assertEqual(quant.replicate_scale, True)

  def test_configure_quantization_is_int8(self):
    for quant_mode in ["train", "serve", "convert"]:
      quant = _configure_quantization(quant_str="int8", mode_str=quant_mode)
      self.assertNotEqual(quant, None)

  @pytest.mark.tpu_only  # b/421002974
  def test_aqt_quantization(self):
    # Without quantization
    inputs, res_einsum, res_dg = _apply()
    self.assertTrue(jnp.array_equal(inputs, res_einsum))
    self.assertEqual(res_einsum.dtype, np.dtype(np.float32))
    self.assertTrue(jnp.array_equal(inputs, res_dg[0][0]))
    self.assertEqual(res_dg.dtype, np.dtype(np.float32))

    # With int8 quantization
    inputs, res_einsum, res_dg = _apply(quant_str="int8")
    self.assertTrue(jnp.greater(jnp.max(inputs), jnp.max(res_einsum)))
    self.assertEqual(res_einsum.dtype, np.dtype(np.float32))
    self.assertTrue(jnp.greater(jnp.max(inputs), jnp.max(res_dg[0][0])))
    # self.assertEqual(res_dg.dtype, np.dtype(np.float32))

  def test_mixed_precision_config_int8w(self):
    quant = _configure_quantization(
        quant_str="intmp",
        quant_cfg_path=os.path.join(MAXTEXT_CONFIGS_DIR, "quantization", "int8_weight_only.json"),
    )
    self.assertTrue(isinstance(quant.quant_dg, dict) and len(quant.quant_dg) == 1)
    # pylint: disable=unsupported-membership-test
    self.assertTrue(quantizations.DEFAULT in quant.quant_dg)
    quant_cfg, _ = quant.quant_dg[quantizations.DEFAULT]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.dtype, None)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 8)

  def test_mixed_precision_config_scale(self):
    quant = _configure_quantization(
        quant_str="intmp",
        quant_cfg_path=os.path.join(
            MAXTEXT_CONFIGS_DIR,
            "quantization",
            "dense_llm_weight_only_scale.json",
        ),
    )
    self.assertTrue(isinstance(quant.quant_dg, dict) and len(quant.quant_dg) == 7)
    # pylint: disable=unsupported-membership-test
    self.assertTrue(quantizations.DEFAULT in quant.quant_dg)
    quant_cfg, _ = quant.quant_dg[quantizations.DEFAULT]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.dtype, None)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 8)
    quant_cfg, _ = quant.quant_dg[_QUERY_REGEX]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.dtype, None)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 4)

  def test_mixed_precision_config_subchannel(self):
    quant = _configure_quantization(
        quant_str="intmp",
        quant_cfg_path=os.path.join(
            MAXTEXT_CONFIGS_DIR,
            "quantization",
            "dense_llm_subchannel.json",
        ),
    )
    self.assertTrue(isinstance(quant.quant_dg, dict) and len(quant.quant_dg) == 7)
    # pylint: disable=unsupported-membership-test
    self.assertTrue(quantizations.DEFAULT in quant.quant_dg)
    quant_cfg, tile_size = quant.quant_dg[quantizations.DEFAULT]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.bits, 8)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 8)
    self.assertEqual(tile_size, -1)
    quant_cfg, tile_size = quant.quant_dg[_QUERY_REGEX]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.bits, 8)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 4)
    self.assertEqual(tile_size, 128)

    quant_cfg, tile_size = quant.quant_dg[_VALUE_REGEX]
    self.assertEqual(quant_cfg.fwd.dg_quantizer.lhs.numerics.bits, 8)
    self.assertEqual(quant_cfg.fwd.dg_quantizer.rhs.numerics.bits, 4)
    self.assertEqual(tile_size, -1)

  def test_remove_quantized_params(self):
    _params = {
        "decoder": {
            "decoder_norm": {"scale": 1.0},
            "layers": {
                "mlp": {
                    "wi_0": {"kernel": 1.0},
                    "wi_1": {"kernel": 1.0},
                    "wo": {"kernel": 1.0},
                },
                "self_attention": {
                    "key": {"kernel": 1.0},
                },
            },
            "logits_dense": {"kernel": 1.0},
        },
    }
    _aqt_vars = {
        "decoder": {
            "layers": {
                "mlp": {
                    "wi_0": {
                        "AqtDotGeneral_0": {
                            "qrhs": {
                                "frozen": aqt_tensor.QTensor(
                                    qvalue=[1.1, 1.0],
                                    scale=[1.0],
                                    scale_t=[1.0],
                                    bias=1.0,
                                )
                            }
                        }
                    },
                    "wi_1": {
                        "AqtDotGeneral_0": {
                            "qrhs": {
                                "frozen": aqt_tensor.QTensor(
                                    qvalue=[1.1, 1.0],
                                    scale=[1.0],
                                    scale_t=[1.0],
                                    bias=1.0,
                                )
                            }
                        }
                    },
                    "wo": {
                        "AqtDotGeneral_0": {
                            "qrhs": {
                                "frozen": aqt_tensor.QTensor(
                                    qvalue=[1.1, 1.0],
                                    scale=[1.0],
                                    scale_t=[1.0],
                                    bias=1.0,
                                )
                            }
                        }
                    },
                },
                "self_attention": {
                    "key": {
                        "AqtDotGeneral_0": {
                            "qrhs": {
                                "frozen": aqt_tensor.QTensor(
                                    qvalue=[1.1, 1.0],
                                    scale=[1.0],
                                    scale_t=[1.0],
                                    bias=1.0,
                                )
                            }
                        }
                    }
                },
            }
        }
    }
    _expected = {
        "decoder": {
            "decoder_norm": {"scale": 1.0},
            "layers": {
                "mlp": {
                    "wi_0": {"kernel": {}},
                    "wi_1": {"kernel": {}},
                    "wo": {"kernel": {}},
                },
                "self_attention": {
                    "key": {"kernel": {}},
                },
            },
            "logits_dense": {"kernel": 1.0},
        }
    }
    result = quantizations.remove_quantized_params(_params, _aqt_vars)
    self.assertEqual(_expected, result)


class QuantTest(unittest.TestCase):
  """Tests for quantized model correctness."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_cached_base_results_nnx"):
      delattr(cls, "_cached_base_results_nnx")
    super().tearDownClass()

  def setUp(self):
    self.cfg = self.init_pyconfig()
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)
    self.inputs = jnp.ones((4, 16))
    self.rng = jax.random.PRNGKey(0)
    self.rtol = 5e-1
    self.atol = 5e-1

  def init_pyconfig(self, **kwargs):
    """Initialize MaxText pyconfig."""
    init_kwargs = {
        "run_name": "test",
        "dataset_type": "synthetic",
        "enable_checkpointing": False,
        "enable_goodput_recording": False,
        "steps": 1,
        "per_device_batch_size": 1,
        "use_qwix_quantization": True,
        "skip_jax_distributed_system": True,
        "base_emb_dim": 16,
        "base_num_query_heads": 1,
        "base_num_kv_heads": 1,
        "base_mlp_dim": 16,
        "base_num_decoder_layers": 1,
        "max_target_length": 16,
    } | kwargs
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **init_kwargs,
    )
    return config

  def get_data(self):
    """Get data."""
    s = (self.cfg.global_batch_size_to_train_on, self.cfg.max_target_length)
    ids = jax.random.randint(self.rng, s, 0, self.cfg.vocab_size)

    decoder_segment_ids = jax.numpy.zeros(s) + DECODING_ACTIVE_SEQUENCE_INDICATOR
    decoder_positions = jnp.stack(
        [jnp.arange(self.cfg.max_target_length, dtype=jnp.int32) for _ in range(self.cfg.global_batch_size_to_train_on)]
    )
    return ids, decoder_segment_ids, decoder_positions

  def pytree_allclose(self, a, b, *, tolerance=0.01):
    """Return True if every pair of leaves is all-close."""
    leaves_a, leaves_b = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return all(jnp.abs(y - x).mean() / (jnp.abs(x).mean() + 1e-8) < tolerance for x, y in zip(leaves_a, leaves_b))

  def print_grad_diff(self, a, b):
    """Print the key path and relative error for each leaf in two gradient PyTrees."""

    def format_key_path(keys):
      return "/".join(str(k) for k in keys)

    def compare_fn(path, x, y):
      rel_error = jnp.abs(y - x).mean() / (jnp.abs(x).mean() + 1e-8)
      print(f"{format_key_path(path)}: relative error = {rel_error}")

    jax.tree_util.tree_map_with_path(compare_fn, a, b)

  def quantization_config(self, quant, logits_tolerance=2e-1, grad_tolerance=5e-1, **kwargs):
    """Run forward pass and backward pass for quantized model and compare with base model."""
    # pylint: disable=protected-access
    cfg = self.init_pyconfig(quantization=quant, **kwargs)
    ids, decoder_segment_ids, decoder_positions = self.get_data()

    qt_model = model_creation_utils.create_model(cfg, self.mesh, rngs=nnx.Rngs(0))
    if getattr(self.__class__, "_cached_base_results_nnx", None) is None:
      base_cfg = self.init_pyconfig(quantization="", **kwargs)
      base_model = model_creation_utils.create_model(base_cfg, self.mesh, rngs=nnx.Rngs(0))

      def loss_base(model):
        logits_b = model(
            decoder_input_tokens=ids,
            decoder_positions=decoder_positions,
            decoder_segment_ids=decoder_segment_ids,
            enable_dropout=False,
        )
        return jnp.mean((logits_b) ** 2), logits_b

      (_, logits_base), grads_base = nnx.jit(nnx.value_and_grad(loss_base, has_aux=True))(base_model)
      self.__class__._cached_base_results_nnx = jax.device_get((grads_base, logits_base))

    grads_base, logits = self.__class__._cached_base_results_nnx

    def loss_quant(model):
      logits_q = model(
          decoder_input_tokens=ids,
          decoder_positions=decoder_positions,
          decoder_segment_ids=decoder_segment_ids,
          enable_dropout=False,
      )
      return jnp.mean((logits_q) ** 2), logits_q

    (_, quant_logits), grads_quant = nnx.jit(nnx.value_and_grad(loss_quant, has_aux=True))(qt_model)

    print("relative error in logits:" f" {jnp.abs(quant_logits - logits).mean() / jnp.abs(logits).mean()}")
    assert jnp.abs(quant_logits - logits).mean() / jnp.abs(logits).mean() < logits_tolerance

    # nnx.grad returns a State object which is a mapping of paths to gradients.
    # Flatten them to check for tolerance.
    grads_base_flat = traversals.flatten_mapping(grads_base)
    grads_quant_flat = traversals.flatten_mapping(grads_quant)

    # Filter for param collections to compare only parameters and not stats/buffers if any
    # Note: NNX grads structure might contain variables like 'kernel', 'bias'.
    # For simplicity we compare all matching keys.
    def flatten_and_filter(grads_flat):
      return {k: v[...] for k, v in grads_flat.items() if hasattr(v, "shape") and "quant_stats" not in str(k)}

    gb_f = flatten_and_filter(grads_base_flat)
    gq_f = flatten_and_filter(grads_quant_flat)

    for k in gb_f:
      if k in gq_f:
        diff = jnp.abs(gb_f[k] - gq_f[k]).mean() / (jnp.abs(gb_f[k]).mean() + 1e-8)
        if diff > grad_tolerance:
          print(f"Gradient mismatch for {k}: rel_error = {diff}")
          assert diff <= grad_tolerance

  @pytest.mark.tpu_only
  def test_int8_quantization(self):
    self.quantization_config("int8")

  @pytest.mark.tpu_only
  def test_fp8_quantization(self):
    self.quantization_config("fp8")

  @pytest.mark.tpu_only
  def test_fp8_full_quantization(self):
    self.quantization_config("fp8_full")

  @pytest.mark.gpu_only
  @pytest.mark.external_serving
  def test_fp8_gpu_quantization(self):
    self.quantization_config("fp8_gpu", grad_tolerance=1.5)

  @pytest.mark.gpu_only
  @pytest.mark.external_serving
  def test_fp8_nanoo_quantization(self):
    self.quantization_config("fp8_nanoo", grad_tolerance=1.5)

  @pytest.mark.skip(reason="No runner with GPU arch >= 89 is available")
  @pytest.mark.gpu_only
  def test_fp8_te_fp8_delayedscaling_quantization(self):
    self.quantization_config("te_fp8_delayedscaling", grad_tolerance=1.0)

  @pytest.mark.skip(reason="No runner with GPU arch >= 89 is available")
  @pytest.mark.gpu_only
  def test_fp8_te_fp8_currentscaling_quantization(self):
    self.quantization_config("te_fp8_currentscaling", grad_tolerance=1.0)

  @pytest.mark.skip(reason="No runner with GPU arch >= 100 is available")
  @pytest.mark.gpu_only
  def test_fp8_te_mxfp8_quantization(self):
    self.quantization_config("te_mxfp8", grad_tolerance=1.0)

  @pytest.mark.skip(reason="No runner with GPU arch >= 100 is available")
  @pytest.mark.gpu_only
  def test_fp8_te_nvfp4_quantization(self):
    self.quantization_config("te_nvfp4", grad_tolerance=1.0)


@pytest.mark.parametrize(
    "group_sizes,k,n,tiling,dtype",
    [
        # m = sum(group_sizes) must be divisible by tm (first element of tiling)
        ([3, 5], 6, 4, (1, 1, 1), jnp.int8),  # m = 8, tm = 8
    ],
)
@pytest.mark.tpu_only
def test_gmm_kernel(group_sizes, k, n, tiling, dtype):
  """Smoke-test + correctness check for the grouped matrix-multiply kernel.

  For each group i, gmm should compute

      lhs[start_i:end_i, :]  @  rhs[i]
  and stitch the results back together along rows.
  """
  group_sizes = jnp.array(group_sizes, dtype=jnp.int32)
  m = int(group_sizes.sum())

  key = jax.random.key(0)
  key, k1, k2 = jax.random.split(key, 3)

  lhs = jax.random.normal(k1, (m, k), dtype=jnp.float32)
  rhs = jax.random.normal(k2, (group_sizes.size, k, n), dtype=jnp.float32)

  # ---- run the Pallas kernel ------------------------------------------------
  base_out = gmm(
      lhs,
      rhs,
      group_sizes,
      tiling=tiling,  # small tiles so the shapes above work
      interpret=True,  # avoids device-specific compilation in CI
      lhs_quantize_dtype=None,
      rhs_quantize_dtype=None,
  ).block_until_ready()

  quant_out = gmm(
      lhs,
      rhs,
      group_sizes,
      tiling=tiling,  # small tiles so the shapes above work
      interpret=True,  # avoids device-specific compilation in CI
      lhs_quantize_dtype=dtype,
      rhs_quantize_dtype=dtype,
  ).block_until_ready()

  assert jnp.abs(quant_out - base_out).mean() / jnp.abs(base_out).mean() < 2e-1


class MaybeQuantizeModelTest(unittest.TestCase):

  def test_maybe_quantize_model_pops_intermediates(self):
    config = pyconfig.initialize(
        [None, get_test_config_path()],
        enable_checkpointing=False,
        quantization="fp8_full",
        use_qwix_quantization=True,
        use_batch_split_schedule=False,
        micro_batch_size_to_train_on=1,
        max_target_length=2,
    )

    class DummyModel(nnx.Module):

      def __init__(self):
        self.param = nnx.Param(jnp.ones((2, 2)))

      def __call__(self, tokens, positions, segment_ids, enable_dropout=False):
        self.sow(nnx.Intermediate, "some_metric", jnp.mean(self.param.get_value()))
        return tokens.astype(jnp.float32) @ self.param.get_value()

    model = DummyModel()

    # Verify that before quantizing, there are no intermediates sowed yet
    self.assertEqual(len(nnx.to_flat_state(nnx.state(model, nnx.Intermediate))), 0)

    # 1. Run maybe_quantize_model (which runs Qwix tracing and then pops intermediates in-place)
    quantized_model = quantizations.maybe_quantize_model(model, config)

    # 2. Extract nnx.Intermediate state to confirm all sowed intermediates were popped
    self.assertEqual(len(nnx.to_flat_state(nnx.state(quantized_model, nnx.Intermediate))), 0)

  def test_nnx_abstract_state_has_no_intermediates(self):
    # Initialize a configuration with Qwix quantization enabled
    config = pyconfig.initialize(
        [None, get_test_config_path()],
        enable_checkpointing=False,
        model_name="deepseek3-tiny",
        attention="dot_product",
        use_qwix_quantization=True,
        use_qk_clip=True,  # This sows QK clip intermediates during the forward pass
    )

    # Create the abstract model
    mesh = jax.make_mesh((1, 1, 1, 1), ("data", "fsdp", "expert", "context"))
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(config, mesh)

    # Split model to extract its state dict
    _, state = nnx.split(abstract_model)
    state_dict = state.to_pure_dict()

    # Assert that intermediates collection is NOT present in the abstract state
    self.assertNotIn("intermediates", state_dict)


class EinsumParent(nnx.Module):
  """Minimal NNX parent for apply_einsum_in_nnx tests."""

  def __init__(self, rngs: nnx.Rngs):
    self.rngs = rngs


class MoEQuantizedEinsumTest(unittest.TestCase):
  """Tests for MoE quantized einsum helpers."""

  def test_nanoo_fp8_einsum_uses_fnuz_dtypes(self):
    quant = quantizations.NANOOFp8Quantization()
    einsum_mod = quant.einsum(dtype=jnp.float32)
    self.assertEqual(einsum_mod.e4m3_dtype, jnp.float8_e4m3fnuz)
    self.assertEqual(einsum_mod.e5m2_dtype, jnp.float8_e5m2fnuz)

  def test_create_fp8_einsum(self):
    for quant_str in ("fp8", "nanoo_fp8"):
      quant = _configure_quantization(quant_str=quant_str)
      einsum = quantizations.create_fp8_einsum(quant, jnp.float32, nnx.Rngs(0))
      lhs = jnp.ones((4, 8))
      rhs = jnp.ones((8, 16))
      result = einsum("ab,bc->ac", lhs, rhs)
      self.assertEqual(result.shape, (4, 16))

  def test_apply_einsum_in_nnx_plain_callable(self):
    parent = EinsumParent(nnx.Rngs(0))
    lhs = jnp.ones((2, 3))
    rhs = jnp.ones((3, 4))
    result = quantizations.apply_einsum_in_nnx(parent, "plain", jnp.einsum, [], "ij,jk->ik", lhs, rhs)
    expected = jnp.einsum("ij,jk->ik", lhs, rhs)
    self.assertTrue(jnp.allclose(result, expected))

  def test_apply_einsum_in_nnx_aqt_reuses_wrapper(self):
    quant = _configure_quantization(quant_str="int8")
    parent = EinsumParent(nnx.Rngs(0))
    lhs = jnp.ones((2, 2))
    rhs = jnp.ones((2, 2))
    aqt_quant: quantizations.AqtQuantization = quant
    einsum = aqt_quant.einsum(mesh_axes=())
    result1 = quantizations.apply_einsum_in_nnx(parent, "aqt_test", einsum, ["aqt"], "bc,ab->ac", lhs, rhs)
    wrapper = getattr(parent, "quant_einsum_aqt_test")
    result2 = quantizations.apply_einsum_in_nnx(parent, "aqt_test", einsum, ["aqt"], "bc,ab->ac", lhs, rhs)
    self.assertIs(getattr(parent, "quant_einsum_aqt_test"), wrapper)
    self.assertEqual(result1.shape, result2.shape)

  def test_init_einsum_in_nnx_skips_plain_callable(self):
    parent = EinsumParent(nnx.Rngs(0))
    quantizations.init_einsum_in_nnx(parent, "plain", jnp.einsum, "ij,jk->ik", jnp.ones((2, 3)), jnp.ones((3, 4)))
    self.assertFalse(hasattr(parent, "quant_einsum_plain"))

  def test_init_einsum_in_nnx_without_parent_quant_and_release_rngs(self):
    quant = _configure_quantization(quant_str="int8", mode_str="convert")
    aqt_quant: quantizations.AqtQuantization = quant
    einsum = aqt_quant.einsum(mesh_axes=())
    lhs = jnp.ones((2, 2))
    rhs = jnp.ones((2, 2))

    # Parent without `.quant` must succeed and preserve rngs by default.
    parent = EinsumParent(nnx.Rngs(0))
    quantizations.init_einsum_in_nnx(parent, "no_quant_attr", einsum, "bc,ab->ac", lhs, rhs)
    wrapper = getattr(parent, "quant_einsum_no_quant_attr")
    self.assertIsNotNone(wrapper.to_nnx__rngs)

    # Explicit quant with needs_apply_rngs=False releases the forked rngs after lazy_init.
    @dataclasses.dataclass
    class _NoApplyRngsQuant:
      needs_apply_rngs: bool = False

    parent_no_rng = EinsumParent(nnx.Rngs(0))
    quantizations.init_einsum_in_nnx(parent_no_rng, "no_rng", einsum, "bc,ab->ac", lhs, rhs, quant=_NoApplyRngsQuant())
    self.assertIsNone(getattr(parent_no_rng, "quant_einsum_no_rng").to_nnx__rngs)


class StaticScaleTest(unittest.TestCase):
  """Tests for static scale extraction."""

  def test_get_static_scale_fixed_symmetric(self):
    scale = quantizations.get_static_scale(jnp.float8_e4m3fn, "fixed,224.0")
    self.assertIsNotNone(scale)
    np.testing.assert_allclose(scale, 0.5, rtol=1e-5)

  def test_get_static_scale_invalid_format(self):
    with self.assertRaises(ValueError):
      quantizations.get_static_scale(jnp.float8_e4m3fn, "fixed,1,2,3")

    with self.assertRaises(ValueError):
      quantizations.get_static_scale(jnp.float8_e4m3fn, "fixed,-200.0,224.0")

    with self.assertRaises(ValueError):
      quantizations.get_static_scale(jnp.float8_e4m3fn, "fixed")

    with self.assertRaises(ValueError):
      quantizations.get_static_scale(jnp.float8_e4m3fn, "absmax")


class LhsScaleTest(unittest.TestCase):
  """Tests for LHS scale extraction in GMM v2 forward."""

  def test_fwd_prepare_lhs_scale_fixed_symmetric(self):

    rule = qwix.QtRule(
        act_qtype=jnp.float8_e4m3fn,
        act_calibration_method="fixed,224.0",
    )
    scale = ops._fwd_prepare_lhs_scale(rule)  # pylint: disable=protected-access
    self.assertIsNotNone(scale)
    self.assertEqual(scale.shape, (1, 1))
    self.assertEqual(scale.dtype, jnp.float32)
    np.testing.assert_allclose(scale, 0.5, rtol=1e-5)

  def test_fwd_prepare_lhs_scale_dynamic_returns_none(self):

    rule = qwix.QtRule(
        act_qtype=jnp.float8_e4m3fn,
        act_calibration_method="absmax",
    )
    scale = ops._fwd_prepare_lhs_scale(rule)  # pylint: disable=protected-access
    self.assertIsNone(scale)

  def test_fwd_prepare_lhs_scale_no_rule_returns_none(self):

    rule = qwix.QtRule(
        act_qtype=None,
        act_calibration_method=None,
    )
    scale = ops._fwd_prepare_lhs_scale(rule)  # pylint: disable=protected-access
    self.assertIsNone(scale)


_QWAG_QTYPE = jnp.float8_e4m3fn


def _qwag_weight(seed, shape, dtype=jnp.float32, std=0.02):
  # numpy rather than jax.random: no XLA compile per weight shape.
  return np.asarray(np.random.default_rng(seed).standard_normal(shape, np.float32) * std).astype(dtype)


def _qwag_as_f32(x):
  return np.asarray(jnp.asarray(x).astype(jnp.float32))


class QwagDynamicScaleTest(parameterized.TestCase):
  """Tests for dynamic (absmax) weight scaling in the fp8 weight all-gather (QWAG)."""

  def _mesh(self):
    """A (2, 2) ("expert", "fsdp") mesh; skips the test on fewer than 4 devices."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("expert", "fsdp"))

  def test_quantize_with_amax_matches_qwix_on_tiny_channels(self):
    """quantize_with_amax uses the installed qwix's scale guard, so tiny channels match qpl.quantize bit-for-bit."""
    w = _qwag_weight(5, (64, 4), std=1.0) * np.array([0.0, 1e-30, 1e-15, 1.0], np.float32)
    amax = jnp.max(jnp.abs(w), axis=0, keepdims=True)
    q = quantizations.quantize_with_amax(w, _QWAG_QTYPE, amax)
    ref = qpl.quantize(w, _QWAG_QTYPE, channelwise_axes=(1,), calibration_method="absmax")
    np.testing.assert_array_equal(_qwag_as_f32(q.qvalue), _qwag_as_f32(ref.qvalue))
    np.testing.assert_array_equal(_qwag_as_f32(q.scale), _qwag_as_f32(ref.scale))

  def test_quantize_with_amax_keeps_tiny_channels(self):
    """Channels with tiny but normal scales keep their values; an all-zero channel quantizes to 0."""
    tiny_scale = qpl.quantize(jnp.full((1, 1), 1e-30, jnp.float32), _QWAG_QTYPE, calibration_method="absmax").scale
    if float(tiny_scale.reshape(())) == 1.0:
      self.skipTest("Installed qwix replaces scales below sqrt(tiny) with 1.0; needs the zero/subnormal-only guard.")
    w = _qwag_weight(5, (64, 4), std=1.0) * np.array([0.0, 1e-30, 1e-15, 1.0], np.float32)
    amax = jnp.max(jnp.abs(w), axis=0, keepdims=True)
    q = quantizations.quantize_with_amax(w, _QWAG_QTYPE, amax)
    deq = _qwag_as_f32(q.qvalue) * _qwag_as_f32(q.scale)
    np.testing.assert_array_equal(deq[:, 0], 0)
    np.testing.assert_array_equal(_qwag_as_f32(q.scale)[:, 0], 1.0)
    for col in (1, 2, 3):
      # Normalize by the channel amax first; squaring 1e-30 values underflows in float32.
      ref, got = w[:, col] / amax[0, col], deq[:, col] / amax[0, col]
      self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 0.1, f"channel {col}")

  @parameterized.named_parameters(
      # shard_embed wi: the amax reduces across the gathered dim 1.
      ("3d_wi_per_channel", (4, 64, 32), P("expert", "fsdp", None), 1, "per_channel"),
      ("3d_wi_per_expert_channel", (4, 64, 32), P("expert", "fsdp", None), 1, "per_expert_channel"),
      # shard_embed wo: the scale is gathered on dim 2.
      ("3d_wo_per_channel", (4, 32, 64), P("expert", None, "fsdp"), 2, "per_channel"),
      ("3d_wo_per_expert_channel", (4, 32, 64), P("expert", None, "fsdp"), 2, "per_expert_channel"),
      ("3d_wo_per_tensor", (4, 32, 64), P("expert", None, "fsdp"), 2, "per_tensor"),
      # shard_exp: the [E, 1, F] scale is gathered on dim 0, also with one expert per device.
      ("3d_exp_per_expert_channel", (4, 64, 32), P("fsdp", None, None), 0, "per_expert_channel"),
      ("3d_exp_per_expert_channel_elocal1", (2, 64, 32), P("fsdp", None, None), 0, "per_expert_channel"),
      ("3d_exp_per_channel_elocal1", (2, 64, 32), P("fsdp", None, None), 0, "per_channel"),
      # moe_flat_fsdp_weights [E * D, F]: the [1, F] scale is viewed as [1, 1, F].
      ("flat_per_channel", (4, 64, 32), P(("expert", "fsdp"), None), 0, "per_channel"),
  )
  def test_ops_quantize_and_gather_weight_equals_quantize_after_gather(self, shape, spec, gather_dim, granularity):
    """Quantizing each shard with its rhs_amax slice, then QWAG, matches qwix absmax on the whole weight."""
    mesh = self._mesh()
    flat = len(spec) == 2
    channelwise_axes = {"per_tensor": (), "per_channel": (2,), "per_expert_channel": (0, 2)}[granularity]
    num_experts = shape[0]
    w3d = _qwag_weight(4, shape, jnp.bfloat16)
    w = w3d.reshape(num_experts * shape[1], shape[2]) if flat else w3d
    w = jax.device_put(w, NamedSharding(mesh, spec))
    (amax,) = jax.jit(lambda w: quantizations.qwag_weight_amax([w], jnp.bfloat16, granularity))(w)
    amax_spec = moe._qwag_amax_pspec(amax, spec)  # pylint: disable=protected-access
    kept_axes = quantizations.qwag_amax_kept_axes(granularity, amax.ndim)
    gathered_shape = (num_experts // mesh.shape["expert"], shape[1], shape[2]) if flat else None
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=_QWAG_QTYPE,
        act_qtype=None,
        bwd_qtype=jnp.float8_e5m2,
        weight_calibration_method="absmax",
        op_names=("gmm",),
    )

    def body(shard, amax):
      lhs = jnp.zeros((8, shard.shape[-1]), shard.dtype)  # Unused: act_qtype=None only exercises the weight path.
      _, rhs = ops._fwd_quantize_activation_and_weight(  # pylint: disable=protected-access
          lhs,
          shard,
          rule,
          use_gmm_v2=True,
          use_manual_quantization=False,
          rhs_is_flat2d=flat,
          rhs_amax=amax,
      )
      rhs = ops._fwd_gather_weight(  # pylint: disable=protected-access
          rhs, [("fsdp", gather_dim)], gathered_shape=gathered_shape, scale_kept_axes=kept_axes
      )
      return rhs.qvalue, rhs.scale

    # Gathered qvalue is [E_local, ...] per expert shard.
    out_spec = P(None if spec[0] == "fsdp" else "expert", None, None)
    scale_out_spec = P("expert", None, None) if (granularity == "per_expert_channel" and spec[0] == "expert") else P()
    # all_gather's output is typed as varying over "fsdp" although every fsdp shard holds the same gathered value.
    qvalue, scale = jax.jit(
        jax.shard_map(body, mesh=mesh, in_specs=(spec, amax_spec), out_specs=(out_spec, scale_out_spec), check_vma=False)
    )(w, amax)

    quantize_ref = functools.partial(
        qpl.quantize, qtype=_QWAG_QTYPE, channelwise_axes=channelwise_axes, calibration_method="absmax"
    )
    ref = jax.jit(quantize_ref)(w3d)
    self.assertEqual(qvalue.shape, shape)
    self.assertEqual(qvalue.dtype, ref.qvalue.dtype)
    self.assertEqual(scale.shape, ref.scale.shape)
    np.testing.assert_array_equal(_qwag_as_f32(qvalue), _qwag_as_f32(ref.qvalue))
    np.testing.assert_array_equal(_qwag_as_f32(scale), _qwag_as_f32(ref.scale))

  @parameterized.named_parameters(
      ("per_expert_channel", "per_expert_channel", False, (1,)),
      ("prefused_per_tensor", "per_tensor", True, (0, 1, 2)),
      ("prefused_per_channel", "per_channel", True, (0, 1)),
  )
  def test_scanned_amax_matches_per_layer_amax(self, granularity, prefused, reduce_axes):
    """The layer-stacked precompute equals the per-layer amax of each weight cast to bf16."""
    num_layers = 2
    wo = _qwag_weight(2, (num_layers, 4, 8, 16), std=0.01)
    if prefused:
      wi = _qwag_weight(0, (num_layers, 4, 16, 16))
      halves = (wi, wi) if granularity == "per_tensor" else (wi[..., :8], wi[..., 8:])
      params, weights = {"wi": wi, "wo": wo}, (*halves, wo)
    else:
      w0, w1 = _qwag_weight(0, (num_layers, 4, 16, 8)), _qwag_weight(1, (num_layers, 4, 16, 8), std=0.05)
      params, weights = {"wi_0": w0, "wi_1": w1, "wo": wo}, (w0, w1, wo)
    amaxes = jax.jit(lambda p: moe.scanned_qwag_weight_amax(p, jnp.bfloat16, granularity))(params)
    for amax, w in zip(amaxes, weights, strict=True):
      w_bf16 = np.asarray(w).astype(jnp.bfloat16).astype(np.float32)
      for layer in range(num_layers):
        expected = np.max(np.abs(w_bf16[layer]), axis=reduce_axes, keepdims=True)
        np.testing.assert_array_equal(_qwag_as_f32(amax[layer]), expected)

  @parameterized.named_parameters(
      ("tuple_0_1_per_tensor", "per_tensor", False, (0, 1)),
      ("tuple_0_1_per_channel", "per_channel", False, (0, 1)),
      ("tuple_0_1_per_expert_channel", "per_expert_channel", False, (0, 1)),
      ("tuple_0_1_prefused_per_tensor", "per_tensor", True, (0, 1)),
      ("tuple_0_1_prefused_per_channel", "per_channel", True, (0, 1)),
      ("tuple_0_1_prefused_per_expert_channel", "per_expert_channel", True, (0, 1)),
      ("tuple_0_2_per_expert_channel", "per_expert_channel", False, (0, 2)),
      ("tuple_0_2_prefused_per_channel", "per_channel", True, (0, 2)),
      ("tuple_0_4_prefused_per_expert_channel", "per_expert_channel", True, (0, 4)),
      ("tuple_0_neg1_prefused_per_expert_channel", "per_expert_channel", True, (0, -1)),
      ("nonzero_single_axis_1_per_expert_channel", "per_expert_channel", False, 1),
      ("nonzero_single_axis_neg1_prefused_per_channel", "per_channel", True, -1),
  )
  def test_scanned_amax_supports_tuple_and_nonzero_layer_axis(self, granularity, prefused, layer_axis):
    """Tuple and non-zero/negative `layer_axis` keep all scan dims and match per-layer amax (incl. prefused wi)."""
    num_blocks, num_local = 2, 3
    reduce_axes = quantizations.qwag_amax_reduce_axes(granularity, 3)

    def place_scan_axes(base, target_axes):
      # Base shape is (B, L, E, K, N) or (L, E, K, N); move leading scan dims to target positions.
      if isinstance(target_axes, int):
        axis = target_axes % base.ndim
        return jnp.moveaxis(base, 0, axis)
      axes = tuple(a % base.ndim for a in target_axes)
      non_scan = [i for i in range(base.ndim) if i not in axes]
      perm = [None] * base.ndim
      for src, dst in enumerate(axes):
        perm[dst] = src
      for offset, dst in enumerate(non_scan):
        perm[dst] = len(axes) + offset
      return jnp.transpose(base, tuple(perm))

    is_tuple = isinstance(layer_axis, tuple)
    scan_shape = (num_blocks, num_local) if is_tuple else (num_local,)
    wo_base = _qwag_weight(2, (*scan_shape, 4, 8, 16), std=0.01)
    if prefused:
      wi_base = _qwag_weight(0, (*scan_shape, 4, 16, 16))
      params = {"wi": place_scan_axes(wi_base, layer_axis), "wo": place_scan_axes(wo_base, layer_axis)}
      halves = (wi_base, wi_base) if granularity == "per_tensor" else (wi_base[..., :8], wi_base[..., 8:])
      ref_bases = (*halves, wo_base)
    else:
      w0_base = _qwag_weight(0, (*scan_shape, 4, 16, 8))
      w1_base = _qwag_weight(1, (*scan_shape, 4, 16, 8), std=0.05)
      params = {
          "wi_0": place_scan_axes(w0_base, layer_axis),
          "wi_1": place_scan_axes(w1_base, layer_axis),
          "wo": place_scan_axes(wo_base, layer_axis),
      }
      ref_bases = (w0_base, w1_base, wo_base)

    amaxes = jax.jit(lambda p: moe.scanned_qwag_weight_amax(p, jnp.bfloat16, granularity, layer_axis=layer_axis))(params)
    for amax, base in zip(amaxes, ref_bases, strict=True):
      norm_axes = (layer_axis % base.ndim,) if isinstance(layer_axis, int) else tuple(a % base.ndim for a in layer_axis)
      # Move scan axes back to leading dims to compare against base[idx].
      other = [i for i in range(amax.ndim) if i not in norm_axes]
      amax_leading = np.asarray(jnp.transpose(amax, (*norm_axes, *other)).astype(jnp.float32))
      base_bf16 = np.asarray(base).astype(jnp.bfloat16).astype(np.float32)
      for idx in np.ndindex(scan_shape):
        expected = np.max(np.abs(base_bf16[idx]), axis=reduce_axes, keepdims=True)
        np.testing.assert_array_equal(amax_leading[idx], expected)

    # Confirm stop_gradient blocks gradients through qwag_weight_amax.
    sample = params["wo"]
    grad = jax.jit(
        jax.grad(lambda w: jnp.sum(quantizations.qwag_weight_amax([w], jnp.float32, granularity, layer_axis)[0]))
    )(sample)
    np.testing.assert_array_equal(np.asarray(grad), np.zeros_like(np.asarray(sample)))

  def test_qwag_weight_amax_layer_axis_validation(self):
    """Rejects duplicate, out-of-range, or excess `layer_axis` entries."""
    w = jnp.ones((2, 4, 8, 16), jnp.float32)
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_channel", layer_axis=(0, 0))
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_channel", layer_axis=(0, -4))
    with self.assertRaisesRegex(ValueError, "out of range"):
      quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_channel", layer_axis=4)
    with self.assertRaisesRegex(ValueError, "out of range"):
      quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_channel", layer_axis=-5)
    with self.assertRaisesRegex(ValueError, "smaller than layer_axis"):
      quantizations.qwag_weight_amax([jnp.ones((2, 2))], jnp.bfloat16, "per_tensor", layer_axis=(0, 1, 2))

  def test_per_expert_channel_collectives_omit_singleton_k_dim(self):
    """Lowered/compiled HLO runs scale all-reduce and all-gather without a singleton K=1 dim before N."""
    mesh = self._mesh()

    # 1. qwag_weight_amax all-reduce(max) across fsdp-sharded K axis (3D and nested 5D).
    w3d = jax.device_put(_qwag_weight(7, (4, 64, 32)), NamedSharding(mesh, P("expert", "fsdp", None)))
    hlo_3d = (
        jax.jit(lambda w: quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_expert_channel")[0])
        .lower(w3d)
        .compile()
        .as_text()
    )
    ar_3d = [line.strip() for line in hlo_3d.splitlines() if "all-reduce(" in line]
    self.assertTrue(ar_3d, f"Expected an all-reduce in compiled HLO:\n{hlo_3d}")
    for line in ar_3d:
      self.assertRegex(line, r"\[2,32\]")
      self.assertNotIn("[2,1,32]", line)

    w5d = jax.device_put(
        _qwag_weight(8, (2, 3, 4, 64, 32)),
        NamedSharding(mesh, P(None, None, "expert", "fsdp", None)),
    )
    hlo_5d = (
        jax.jit(lambda w: quantizations.qwag_weight_amax([w], jnp.bfloat16, "per_expert_channel", layer_axis=(0, 1))[0])
        .lower(w5d)
        .compile()
        .as_text()
    )
    ar_5d = [line.strip() for line in hlo_5d.splitlines() if "all-reduce(" in line]
    self.assertTrue(ar_5d, f"Expected an all-reduce in compiled HLO:\n{hlo_5d}")
    for line in ar_5d:
      self.assertRegex(line, r"\[2,3,2,32\]")
      self.assertNotIn("[2,3,2,1,32]", line)

    # 2. _fwd_gather_weight scale all-gather squeezes singleton K dim (axis 0 for shard_exp, axis 2 for wo).
    def lower_scale_ag(scale_shape, scale_spec, gather_dim, kept_axes, out_spec):
      scale = jax.device_put(jnp.ones(scale_shape, jnp.bfloat16), NamedSharding(mesh, scale_spec))

      def body(s):
        q = qpl.QArray(qvalue=jnp.zeros((1, 1, 1), jnp.float8_e4m3fn), scale=s)
        gathered = ops._fwd_gather_weight(  # pylint: disable=protected-access
            q, [("fsdp", gather_dim)], scale_kept_axes=kept_axes
        )
        return gathered.scale

      return (
          jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(scale_spec,), out_specs=out_spec, check_vma=False))
          .lower(scale)
          .as_text(dialect="hlo")
      )

    # shard_exp on dim 0: per-device scale [2, 1, 32] -> all-gather [2, 32] -> [4, 32] (no [4, 1, 32]).
    hlo_exp = lower_scale_ag((4, 1, 32), P("fsdp", None, None), 0, (0, 2), P())
    ag_exp = [line.strip() for line in hlo_exp.splitlines() if "all-gather(" in line and "bf16" in line]
    self.assertTrue(ag_exp, f"Expected a scale all-gather in HLO:\n{hlo_exp}")
    for line in ag_exp:
      self.assertIn("bf16[4,32]", line)
      self.assertNotIn("bf16[4,1,32]", line)

    # shard_embed wo on dim 2: per-device scale [2, 1, 32] -> all-gather [2, 32] -> [2, 64] (no [2, 1, 64]).
    hlo_wo = lower_scale_ag((4, 1, 64), P("expert", None, "fsdp"), 2, (0, 2), P("expert", None, None))
    ag_wo = [line.strip() for line in hlo_wo.splitlines() if "all-gather(" in line and "bf16" in line]
    self.assertTrue(ag_wo, f"Expected a scale all-gather in HLO:\n{hlo_wo}")
    for line in ag_wo:
      self.assertIn("bf16[2,64]", line)
      self.assertNotIn("bf16[2,1,64]", line)

    # per_channel wo on dim 2: per-device scale [1, 1, 32] -> all-gather [1, 32] -> [1, 64].
    hlo_pc = lower_scale_ag((1, 1, 64), P(None, None, "fsdp"), 2, (2,), P())
    ag_pc = [line.strip() for line in hlo_pc.splitlines() if "all-gather(" in line and "bf16" in line]
    self.assertTrue(ag_pc, f"Expected a scale all-gather in HLO:\n{hlo_pc}")
    for line in ag_pc:
      self.assertIn("bf16[1,64]", line)
      self.assertNotIn("bf16[1,1,64]", line)

  def test_gmm_requires_amax_for_dynamic_qwag(self):
    """Dynamic QWAG never quantizes a shard with its own amax: gmm raises without rhs_amax."""
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        weight_calibration_method="absmax",
        act_calibration_method="absmax",
        bwd_calibration_method="absmax",
        op_names=("gmm",),
    )
    lhs = jnp.ones((128, 128), jnp.bfloat16)
    rhs = jnp.ones((2, 32, 128), jnp.bfloat16)
    group_sizes = jnp.array([64, 64], jnp.int32)
    with self.assertRaisesRegex(ValueError, "needs rhs_amax"):
      ops.gmm(
          lhs,
          rhs,
          group_sizes,
          use_qwix_quantization=True,
          qwix_rule=rule,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          weight_gather_axes=[("fsdp", 1)],
      )
    with self.assertRaisesRegex(ValueError, "not supported with disable_channelwise_axes"):
      ops.gmm(
          lhs,
          rhs,
          group_sizes,
          use_qwix_quantization=True,
          qwix_rule=dataclasses.replace(rule, disable_channelwise_axes=True),
          use_tokamax_backend=True,
          use_gmm_v2=True,
          weight_gather_axes=[("fsdp", 1)],
          rhs_amax=jnp.ones((1, 1, 128), jnp.bfloat16),
      )


class QwixWeightGradTilingTest(unittest.TestCase):
  """Weight-gradient tiling in the Qwix quantization rule."""

  def _qwix_fp8_rule(self, *extra):
    cfg = pyconfig.initialize(
        ["", get_test_config_path(), "quantization=fp8", "use_qwix_quantization=true", *extra],
        run_name="qwix_weight_grad_tiling_test",
        skip_jax_distributed_system=True,
    )
    return quantizations.get_quantization_rule(cfg)[-1]

  def test_qwix_weight_grad_is_not_tiled_by_default(self):
    # Tiling the weight-gradient contraction makes XLA all-reduce the full gradient under FSDP.
    self.assertIsNone(self._qwix_fp8_rule().bwd_weight_grad_tile_size)

  def test_qwix_weight_grad_tile_count_sets_tile_size(self):
    self.assertEqual(self._qwix_fp8_rule("qwix_bwd_weight_grad_tile_count=4").bwd_weight_grad_tile_size, 0.25)

  def test_qwix_weight_grad_tile_count_must_be_positive(self):
    with self.assertRaises(ValueError):
      self._qwix_fp8_rule("qwix_bwd_weight_grad_tile_count=0")


class RouterProjQwixInterceptionTest(unittest.TestCase):
  """Verifies Qwix interception behavior for the MoE router projection."""

  def _assert_router_proj_interception(self, quantize_router_proj: bool):
    """Verifies Qwix interception behavior for the MoE router (gate) projection."""
    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "model_name=deepseek3-671b",
            "quantization=fp8_full",
            "use_qwix_quantization=true",
            "per_device_batch_size=1",
            "max_target_length=16",
            f"quantize_router_proj={quantize_router_proj}",
        ],
        run_name="deepseek3_router_proj_quantize_test",
        skip_jax_distributed_system=True,
    )
    rules = quantizations.get_quantization_rule(cfg)
    with self.assertLogs(absl_logging.get_absl_logger(), level="DEBUG") as cm:
      # Create abstract model using nnx.eval_shape (0 FLOPs, 0 device allocation)
      _, _ = model_creation_utils.create_nnx_abstract_model(cfg)

    gate_logs = [log for log in cm.output if "/gate'" in log and "op=dot_general" in log]
    self.assertTrue(gate_logs, "Expected gate dot_general operations to be traced by Qwix")
    for log in gate_logs:
      self.assertIn("rule=0", log)

    other_logs = [log for log in cm.output if "shared_experts" in log and "op=dot_general" in log]
    self.assertTrue(other_logs, "Expected shared_experts dot_general operations to be traced by Qwix")

    if quantize_router_proj:
      self.assertEqual(len(rules), 1)
      self.assertIsNotNone(rules[0].weight_qtype)
      for log in other_logs:
        self.assertIn("rule=0", log)
    else:
      self.assertEqual(len(rules), 2)
      self.assertIsNone(rules[0].weight_qtype)
      for log in other_logs:
        self.assertIn("rule=1", log)

  def test_deepseek3_quantize_router_proj_true_intercepts_gate_ops(self):
    """DeepSeek3 with quantize_router_proj=True intercepts gate ops with quantized rule=0."""
    self._assert_router_proj_interception(quantize_router_proj=True)

  def test_deepseek3_quantize_router_proj_false_leaves_gate_unquantized(self):
    """DeepSeek3 with quantize_router_proj=False matches unquantized rule=0 (weight_qtype=None) for gate."""
    self._assert_router_proj_interception(quantize_router_proj=False)


class LogitsProjQwixTest(unittest.TestCase):
  """Verifies Qwix rule generation and interception behavior for logits projection (logits_dense)."""

  def _assert_logits_proj_interception(self, quantize_logits_proj: bool, expected_rule: str):
    """Verifies Qwix interception behavior for the logits projection."""
    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "model_name=deepseek3-671b",
            "quantization=fp8_full",
            "use_qwix_quantization=true",
            "per_device_batch_size=1",
            "max_target_length=16",
            f"quantize_logits_proj={quantize_logits_proj}",
        ],
        run_name="deepseek3_logits_proj_quantize_test",
        skip_jax_distributed_system=True,
    )
    with self.assertLogs(absl_logging.get_absl_logger(), level="DEBUG") as cm:
      # Create abstract model using nnx.eval_shape (0 FLOPs, 0 device allocation)
      _, _ = model_creation_utils.create_nnx_abstract_model(cfg)

    logits_dense_logs = [log for log in cm.output if "module='decoder/logits_dense'" in log and "op=dot_general" in log]
    self.assertTrue(logits_dense_logs, "Expected logits_dense dot_general operations to be traced by Qwix")
    for log in logits_dense_logs:
      self.assertIn(expected_rule, log)

  def test_deepseek3_quantize_logits_proj_true_intercepts_logits_dense(self):
    """DeepSeek3 with quantize_logits_proj=True intercepts logits_dense ops with quantized rule=0."""
    self._assert_logits_proj_interception(quantize_logits_proj=True, expected_rule="rule=0")

  def test_deepseek3_quantize_logits_proj_false_leaves_logits_dense_unquantized(self):
    """DeepSeek3 with quantize_logits_proj=False leaves logits_dense unquantized (rule=None)."""
    self._assert_logits_proj_interception(quantize_logits_proj=False, expected_rule="rule=None")

  def test_logits_proj_calibration_methods(self):
    """Verifies logits_dense QtRule calibration method inheritance and override."""
    for override, expected in [("", "fixed,-224,224"), ("absmax", "absmax")]:
      extra = [f"logits_proj_quant_calibration_method={override}"] if override else []
      cfg = pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "model_name=deepseek3-671b",
              "quantization=fp8_full",
              "use_qwix_quantization=true",
              "weight_quantization_calibration_method=fixed,-224,224",
              "act_quantization_calibration_method=fixed,-224,224",
              "quantize_logits_proj=true",
              *extra,
          ],
          run_name="logits_proj_calib_test",
          skip_jax_distributed_system=True,
      )
      rule = [
          r for r in quantizations.get_fp8_full_qwix_rule_w_sparsity(cfg) if r.module_path == "decoder/logits_dense.*"
      ][0]
      self.assertEqual((rule.weight_calibration_method, rule.act_calibration_method), (expected, expected))

  def test_logits_proj_bwd_calibration_methods(self):
    """Verifies logits_dense QtRule bwd calibration inheritance and override of both gradient arms."""
    for override, expected_dlhs, expected_drhs in [
        ("", "absmax", "fixed,0.01"),
        ("absmax,1.5", "absmax,1.5", "absmax,1.5"),
    ]:
      extra = [f"logits_proj_bwd_quant_calibration_method={override}"] if override else []
      cfg = pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "model_name=deepseek3-671b",
              "quantization=fp8_full",
              "use_qwix_quantization=true",
              "bwd_quantization_calibration_method=absmax",
              "drhs_grad_quantization_calibration_method=fixed,0.01",
              "quantize_logits_proj=true",
              *extra,
          ],
          run_name="logits_proj_bwd_calib_test",
          skip_jax_distributed_system=True,
      )
      rule = [
          r for r in quantizations.get_fp8_full_qwix_rule_w_sparsity(cfg) if r.module_path == "decoder/logits_dense.*"
      ][0]
      self.assertEqual(rule.bwd_calibration_method, expected_dlhs)
      self.assertEqual(rule.additional_qt_config["drhs_grad_calibration_method"], expected_drhs)


class DisableChannelwiseAxesQwixRuleTest(unittest.TestCase):
  """`qwix_disable_channelwise_axes` splits the fp8_full decoder-layer rule so only `gmm` gets per-tensor scales."""

  def _fp8_full_rules(self, *extra):
    """Returns the fp8_full Qwix rules for a fixed-calibration config with `extra` overrides."""
    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "quantization=fp8_full",
            "use_qwix_quantization=true",
            "weight_quantization_calibration_method=fixed,-224,224",
            "act_quantization_calibration_method=fixed,-224,224",
            *extra,
        ],
        run_name="qwix_disable_channelwise_axes_test",
        skip_jax_distributed_system=True,
    )
    # The decoder-layer rules are appended last, after the router/logits-specific ones.
    return quantizations.get_fp8_full_qwix_rule_w_sparsity(cfg)

  def test_default_keeps_one_channelwise_rule_for_all_ops(self):
    rule = self._fp8_full_rules()[-1]
    self.assertEqual(tuple(rule.op_names), ("dot_general", "gmm", "ragged_dot"))
    self.assertFalse(rule.disable_channelwise_axes)

  def test_disable_channelwise_axes_only_on_gmm(self):
    rules = self._fp8_full_rules("qwix_disable_channelwise_axes=true")
    by_ops = {tuple(r.op_names): r for r in rules[-2:]}
    self.assertEqual(set(by_ops), {("gmm",), ("dot_general", "ragged_dot")})
    self.assertTrue(by_ops[("gmm",)].disable_channelwise_axes)
    self.assertFalse(by_ops[("dot_general", "ragged_dot")].disable_channelwise_axes)
    # Both halves share the module path, dtypes and calibration; only the scale granularity differs.
    for rule in by_ops.values():
      self.assertEqual(rule.module_path, rules[-1].module_path)
      self.assertEqual(rule.weight_qtype, jnp.float8_e4m3fn)
      self.assertEqual(rule.bwd_qtype, jnp.float8_e5m2)
      self.assertEqual(rule.weight_calibration_method, "fixed,-224,224")
      self.assertEqual(rule.act_calibration_method, "fixed,-224,224")


class _SkipNnxInitLayerBlock(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(4, 4, rngs=rngs)

  def __call__(self, x):
    return self.linear(x)


class _SkipNnxInitDecoder(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    self.layers = _SkipNnxInitLayerBlock(rngs)

  def __call__(self, x):
    return self.layers(x)


class _SkipNnxInitModel(nnx.Module):
  """Minimal NNX model whose `decoder/layers` path matches Qwix rules."""

  def __init__(self, rngs: nnx.Rngs):
    self.decoder = _SkipNnxInitDecoder(rngs)

  def __call__(self, tokens, positions, segment_ids, enable_dropout=False):
    self.sow(nnx.Intermediate, "probe", jnp.ones((1,)))
    return self.decoder(tokens.astype(jnp.float32) * 0.25)


class MaybeQuantizeModelSkipNnxInitTest(parameterized.TestCase):
  """Tests `maybe_quantize_model` `skip_nnx_init` eligibility, safety, and parity."""

  def _init_cfg(self, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        base_output_directory=self.create_tempdir().full_path,
        enable_checkpointing=False,
        use_qwix_quantization=True,
        use_batch_split_schedule=False,
        micro_batch_size_to_train_on=1,
        max_target_length=4,
        **overrides,
    )

  def _quantize_spied(self, model, cfg):
    with (
        mock.patch.object(_SkipNnxInitModel, "__call__", autospec=True, wraps=_SkipNnxInitModel.__call__) as call_spy,
        mock.patch.object(quantizations.qwix, "quantize_model", wraps=quantizations.qwix.quantize_model) as qwix_spy,
    ):
      qm = quantizations.maybe_quantize_model(model, cfg)
    return qm, call_spy.call_count, qwix_spy.call_args

  @parameterized.parameters("int8", "fp8", "fp8_e5m2", "int4", "fp4")
  def test_stateless_recipes_skip_nnx_init_and_match_eager(self, recipe):
    cfg = self._init_cfg(quantization=recipe)
    qm_fast, calls, qwix_call = self._quantize_spied(_SkipNnxInitModel(nnx.Rngs(0)), cfg)
    self.assertEqual(calls, 0)
    self.assertEqual(len(qwix_call.args), 2)
    self.assertTrue(qwix_call.kwargs.get("skip_nnx_init"))

    tok = jnp.arange(1, 5, dtype=jnp.int32).reshape(1, 4)
    pos = jnp.zeros((1, 4), dtype=jnp.int32)
    seg = jnp.ones((1, 4), dtype=jnp.int32)
    jaxpr_text = str(jax.make_jaxpr(lambda mod: mod(tok, pos, seg))(qm_fast))
    self.assertIn("dot_general_qt_fwd", jaxpr_text)
    expected_qtype = {"int4": "int4", "fp4": "float4_e2m1fn"}.get(recipe)
    if expected_qtype is not None:
      self.assertIn(f"new_dtype={expected_qtype}", jaxpr_text)

    if recipe in ("int8", "fp8", "fp8_e5m2"):
      # XLA CPU only executes byte-wide Qwix kernels; verify eager vs skip parity on CPU-runnable recipes.
      @nnx.jit
      def jit_fwd_and_grad(mod):
        def loss_fn(x):
          y = x(tok, pos, seg, enable_dropout=False)
          return jnp.sum(y**2), y

        (loss, y), grads = nnx.value_and_grad(loss_fn, has_aux=True)(mod)
        return y, loss, grads

      m_ref = _SkipNnxInitModel(nnx.Rngs(0))
      qm_ref = qwix.quantize_model(m_ref, quantizations.get_qt_provider(cfg), tok, pos, seg, enable_dropout=False)
      nnx.pop(qm_ref, nnx.Intermediate)
      for _, val in nnx.graph.iter_graph(qm_ref):
        if hasattr(val, "__dict__") and "qwix_rngs" in val.__dict__:
          del val.qwix_rngs

      y_fast, loss_fast, grads_fast = jit_fwd_and_grad(qm_fast)
      y_ref, loss_ref, grads_ref = jit_fwd_and_grad(qm_ref)
      y_float = _SkipNnxInitModel(nnx.Rngs(0))(tok, pos, seg)
      self.assertEqual(jax.tree.structure(nnx.state(qm_fast)), jax.tree.structure(nnx.state(qm_ref)))
      np.testing.assert_array_equal(np.asarray(y_fast), np.asarray(y_ref))
      np.testing.assert_array_equal(np.asarray(loss_fast), np.asarray(loss_ref))
      self.assertGreater(float(jnp.max(jnp.abs(y_fast - y_float))), 1e-4)
      for gf, gr in zip(jax.tree.leaves(grads_fast), jax.tree.leaves(grads_ref), strict=True):
        np.testing.assert_array_equal(np.asarray(gf), np.asarray(gr))

  @parameterized.parameters(
      ("fp8_full", {"quantization": "fp8_full"}),
      ("multipass", {"quantization": "multipass", "qwix_multipass_mode": "three_pass_fp8"}),
      ("fp8_gpu", {"quantization": "fp8_gpu"}),
      ("fp8_nanoo", {"quantization": "fp8_nanoo"}),
      ("sparsity", {"quantization": "", "weight_sparsity_n": 2, "weight_sparsity_m": 4}),
  )
  def test_stateful_or_override_configs_keep_eager_init(self, _, overrides):
    qm, calls, qwix_call = self._quantize_spied(_SkipNnxInitModel(nnx.Rngs(0)), self._init_cfg(**overrides))
    self.assertEqual(calls, 1)
    self.assertFalse(qwix_call.kwargs.get("skip_nnx_init", False))
    self.assertEmpty(nnx.to_flat_state(nnx.state(qm, nnx.Intermediate)))

  def test_custom_and_stateful_provider_rules_keep_eager_init(self):
    class _CustomProvider(qwix.QtProvider):
      pass

    class _CustomRule(qwix.QtRule):
      pass

    cfg = self._init_cfg(quantization="int8")
    static_rule = qwix.QtRule(module_path=r"decoder/.*", weight_qtype=jnp.int8, act_qtype=jnp.int8, act_static_scale=True)
    sr_rule = qwix.QtRule(
        module_path=r"nonexistent/.*",
        weight_qtype=jnp.int8,
        act_qtype=jnp.int8,
        bwd_qtype=jnp.int8,
        bwd_stochastic_rounding="uniform",
    )
    for provider, expect_quant_stat in (
        (qwix.QtProvider([static_rule]), True),
        (qwix.QtProvider([sr_rule]), False),
        (qwix.QtProvider([_CustomRule(module_path=r"decoder/.*", weight_qtype=jnp.int8)]), False),
        (_CustomProvider([qwix.QtRule(module_path=r"decoder/.*", weight_qtype=jnp.int8)]), False),
    ):
      with mock.patch.object(quantizations, "get_qt_provider", return_value=provider):
        qm, calls, qwix_call = self._quantize_spied(_SkipNnxInitModel(nnx.Rngs(0)), cfg)
      self.assertEqual(calls, 1)
      self.assertFalse(qwix_call.kwargs.get("skip_nnx_init", False))
      if expect_quant_stat:
        self.assertNotEmpty([v for _, v in nnx.to_flat_state(nnx.state(qm)) if isinstance(v, qwix.QuantStat)])

    # Unrecognized non-default rule fields fall back to eager init; default (None/False) fields remain eligible.
    reduced_fields = getattr(quantizations, "_STATELESS_QT_RULE_FIELDS") - {"tile_size"}
    with mock.patch.object(quantizations, "_STATELESS_QT_RULE_FIELDS", reduced_fields):
      with mock.patch.object(
          quantizations,
          "get_qt_provider",
          return_value=qwix.QtProvider([qwix.QtRule(module_path=r"decoder/.*", tile_size=128)]),
      ):
        _, calls_tiled, _ = self._quantize_spied(_SkipNnxInitModel(nnx.Rngs(0)), cfg)
      self.assertEqual(calls_tiled, 1)
      with mock.patch.object(
          quantizations,
          "get_qt_provider",
          return_value=qwix.QtProvider([qwix.QtRule(module_path=r"decoder/.*", tile_size=None)]),
      ):
        _, calls_untiled, _ = self._quantize_spied(_SkipNnxInitModel(nnx.Rngs(0)), cfg)
      self.assertEqual(calls_untiled, 0)

  def test_fail_closed_variable_tree_check_and_ignores_intermediates(self):
    cfg = self._init_cfg(quantization="int8")
    orig_quantize_model = quantizations.qwix.quantize_model

    def inject_var(name, var_factory):
      def _wrapped(model, provider, **kwargs):
        qm = orig_quantize_model(model, provider, **kwargs)
        setattr(qm, name, var_factory())
        return qm

      return _wrapped

    with mock.patch.object(
        quantizations.qwix,
        "quantize_model",
        side_effect=inject_var("injected_stat", lambda: qwix.QuantStat(jnp.zeros(()))),
    ):
      with self.assertRaisesRegex(RuntimeError, "injected_stat"):
        quantizations.maybe_quantize_model(_SkipNnxInitModel(nnx.Rngs(0)), cfg)

    with mock.patch.object(
        quantizations.qwix,
        "quantize_model",
        side_effect=inject_var("injected_tmp", lambda: nnx.Intermediate(jnp.zeros(()))),
    ):
      qm = quantizations.maybe_quantize_model(_SkipNnxInitModel(nnx.Rngs(0)), cfg)
    self.assertEmpty(nnx.to_flat_state(nnx.state(qm, nnx.Intermediate)))


if __name__ == "__main__":
  absltest.main()
