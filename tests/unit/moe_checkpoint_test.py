# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for optional TransformerEngine MoE arguments."""

# These tests directly exercise the private checkpoint compatibility helper.
# pylint: disable=protected-access


import sys
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
from maxtext.configs.types import TEMoEDispatchQuantization
from maxtext.layers import moe
import pytest


def test_te_moe_checkpoint_kwargs_for_supported_signature():
  def te_moe(
      *,
      wi_0_checkpoint_name=None,
      wi_1_checkpoint_name=None,
      wo_checkpoint_name=None,
      dispatch_checkpoint_name=None,
      combine_checkpoint_name=None,
  ):
    del wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name
    del dispatch_checkpoint_name, combine_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
      "wo_checkpoint_name": "moe_mlpwo",
      "dispatch_checkpoint_name": "te_moe_dispatch_remat_location",
  }


def test_te_moe_checkpoint_kwargs_for_previous_signature():
  def te_moe(*, wi_0_checkpoint_name=None, wi_1_checkpoint_name=None, wo_checkpoint_name=None):
    del wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
      "wo_checkpoint_name": "moe_mlpwo",
  }


def test_te_moe_checkpoint_kwargs_for_partial_signature():
  def older_te_moe(*, wi_0_checkpoint_name=None, wi_1_checkpoint_name=None):
    del wi_0_checkpoint_name, wi_1_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(older_te_moe) == {
      "wi_0_checkpoint_name": "moe_mlpwi_0",
      "wi_1_checkpoint_name": "moe_mlpwi_1",
  }


def test_te_moe_checkpoint_kwargs_for_ep_only_signature():
  def te_moe(*, dispatch_checkpoint_name=None):
    del dispatch_checkpoint_name

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {
      "dispatch_checkpoint_name": "te_moe_dispatch_remat_location",
  }


def test_te_moe_checkpoint_kwargs_for_legacy_signature():
  def te_moe():
    pass

  assert moe._get_te_moe_checkpoint_kwargs(te_moe) == {}


def test_te_moe_cudnn_gmm_fusion_default_is_omitted():
  assert not moe._get_te_moe_cudnn_gmm_fusion_kwargs(False)


def test_te_moe_cudnn_gmm_fusion_can_be_disabled():
  assert moe._get_te_moe_cudnn_gmm_fusion_kwargs(True) == {"use_cudnn_fusion": False}


def test_te_moe_weight_layout_is_standard_when_supported():
  def te_moe(*, cudnn_native_weight_layout=None):
    del cudnn_native_weight_layout

  assert moe._get_te_moe_weight_layout_kwargs(te_moe) == {"cudnn_native_weight_layout": False}


def test_te_moe_weight_layout_is_omitted_for_older_signature():
  def te_moe():
    pass

  assert not moe._get_te_moe_weight_layout_kwargs(te_moe)


def _te_moe_with_dispatch_quantizer(*, dispatch_quantizer=None):
  del dispatch_quantizer


def test_te_moe_dispatch_quantization_auto_selects_mxfp8_when_supported():
  for mode in (TEMoEDispatchQuantization.AUTO, TEMoEDispatchQuantization.MXFP8):
    resolved = moe._resolve_te_moe_dispatch_quantization(_te_moe_with_dispatch_quantizer, mode, "te_mxfp8", 7168)
    assert resolved is TEMoEDispatchQuantization.MXFP8


def test_te_moe_dispatch_quantization_auto_falls_back_to_bf16():
  def older_te_moe():
    pass

  for moe_fn, te_gmm_quantization, hidden_size in (
      (_te_moe_with_dispatch_quantizer, "te_no_quant", 7168),
      (_te_moe_with_dispatch_quantizer, "te_mxfp8", 2880),
      (older_te_moe, "te_mxfp8", 7168),
  ):
    resolved = moe._resolve_te_moe_dispatch_quantization(moe_fn, "auto", te_gmm_quantization, hidden_size)
    assert resolved is TEMoEDispatchQuantization.BF16
    with pytest.raises(ValueError, match="te_moe_dispatch_quantization=mxfp8 requires"):
      moe._resolve_te_moe_dispatch_quantization(moe_fn, "mxfp8", te_gmm_quantization, hidden_size)
  resolved = moe._resolve_te_moe_dispatch_quantization(_te_moe_with_dispatch_quantizer, "bf16", "te_mxfp8", 7168)
  assert resolved is TEMoEDispatchQuantization.BF16


def test_te_moe_dispatch_quantizer_is_omitted_for_bf16():
  assert not moe._get_te_moe_dispatch_quantizer_kwargs(_te_moe_with_dispatch_quantizer, "bf16", "te_mxfp8", 7168)


def test_te_moe_dispatch_quantizer_is_mxfp8_e4m3_rowwise():
  # Stub only transformer_engine.jax.quantize, so the MXFP8 branch runs without TransformerEngine installed.
  quantize = SimpleNamespace(
      QuantizerFactory=mock.Mock(),
      ScalingMode=SimpleNamespace(MXFP8_1D_SCALING="MXFP8_1D_SCALING"),
      QuantizeLayout=SimpleNamespace(ROWWISE="ROWWISE"),
  )
  with mock.patch.dict(sys.modules, {"transformer_engine.jax.quantize": quantize}):
    kwargs = moe._get_te_moe_dispatch_quantizer_kwargs(_te_moe_with_dispatch_quantizer, "auto", "te_mxfp8", 7168)
  quantize.QuantizerFactory.create.assert_called_once_with(
      scaling_mode="MXFP8_1D_SCALING", q_dtype=jnp.float8_e4m3fn, q_layout="ROWWISE"
  )
  assert kwargs == {"dispatch_quantizer": quantize.QuantizerFactory.create.return_value}
