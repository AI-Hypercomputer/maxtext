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

"""CPU tests for moe_fp8_fake_quant_hoist (off / absmax / gather8 / gather8_vmem)."""

import os
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops as megablox_ops
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.m3.core import moe as m3_moe
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
import yaml

_FP8_NEG_ZERO = 0x80  # float8_e4m3fn -0.0
_BF16_NEG_ZERO = 0x8000
_EXPERTS, _TOP_K, _EMB, _MOE_MLP, _SEQ, _VOCAB, _LAYERS = 8, 2, 128, 64, 32, 256, 8


def _bits(x):
  """Returns the array's raw bits as unsigned integers, so equality means bit-identical (-0.0 != +0.0)."""
  x = np.asarray(jax.device_get(x))
  return x.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[x.dtype.itemsize])


def _pycfg(*argv, **overrides):
  """Returns a pyconfig built from the test base.yml, `argv` and `overrides`."""
  kwargs = {
      "run_name": "fp8_fake_quant_hoist",
      "enable_checkpointing": False,
      "log_config": False,
      "skip_jax_distributed_system": True,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path(), *argv], **kwargs)


def _valid_in_vmem_kwargs(**overrides):
  """Returns MaxTextConfig / RLConfig kwargs valid with moe_fp8_fake_quant_hoist='gather8_vmem'."""
  base = {
      "run_name": "fp8_fq_in_vmem_test",
      "hardware": "tpu",
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "base_emb_dim": 256,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
      "fp8_moe_fake_quant": True,
      "moe_fp8_fake_quant_hoist": "gather8_vmem",
  }
  base.update(overrides)
  return base


def _crafted_weight(rng, e=4, d=64, c=32):
  """Creates a bf16 (experts, in, out) weight with entries that round to fp8 -0.0, plus exact +0.0 and -0.0."""
  w = rng.standard_normal((e, d, c)).astype(np.float32) * 0.02
  w[:, 0, :] = 0.5 * np.sign(rng.standard_normal((e, c)))
  tiny = rng.random((e, d, c)) < 0.05
  w[tiny] = -rng.random(int(tiny.sum())).astype(np.float32) * 1e-7
  w[:, 5, :7] = 0.0
  w[:, 6, :7] = -0.0
  return jnp.asarray(w, jnp.bfloat16)


class QuantizationFunctionsTest(parameterized.TestCase):
  """Tests quantizations.py primitives: hoisted absmax, stacked absmax, FP8 codes, and Fp8SteWeight STE."""

  def test_hoisted_absmax_is_bit_identical(self):
    w = _crafted_weight(np.random.default_rng(0))
    absmax = jnp.max(jnp.abs(w), axis=(1,), keepdims=True)
    hoisted = jax.jit(lambda w, a: quantizations.fake_quantize_weight_per_channel(w, absmax=a))(w, absmax)
    inline = jax.jit(quantizations.fake_quantize_weight_per_channel)(w)
    np.testing.assert_array_equal(_bits(hoisted), _bits(inline))

  def test_absmax_of_wrong_shape_or_with_block_size_raises(self):
    w = _crafted_weight(np.random.default_rng(0))
    with self.assertRaisesRegex(ValueError, "absmax must be the per-channel abs-max"):
      quantizations.quantize_weight_per_channel(w, absmax=jnp.max(jnp.abs(w), axis=(2,), keepdims=True))
    with self.assertRaisesRegex(ValueError, "block_size=None"):
      quantizations.quantize_weight_per_channel(w, block_size=32, absmax=jnp.max(jnp.abs(w), axis=(1,), keepdims=True))

  def test_stacked_absmax_matches_each_layer(self):
    rng = np.random.default_rng(1)
    num_layers = 3
    stacked = jnp.asarray(rng.standard_normal((4, num_layers, 64, 32)), jnp.bfloat16)  # param_scan_axis = 1
    got = quantizations.stacked_per_channel_absmax(stacked, layer_axis=1)
    want = jnp.stack([jnp.max(jnp.abs(stacked[:, i]), axis=(1,), keepdims=True) for i in range(num_layers)])
    self.assertEqual(got.shape, (num_layers, 4, 1, 32))
    np.testing.assert_array_equal(_bits(got), _bits(want))
    # Nested hierarchical scan (e.g. Qwen3.5/Gemma4 scannable blocks): 5D (E, blocks, local, K, N).
    nested = jnp.asarray(rng.standard_normal((4, 2, 3, 64, 32)), jnp.bfloat16)
    got_nested = quantizations.stacked_per_channel_absmax(nested, layer_axis=1)
    want_nested = jnp.stack(
        [jnp.stack([jnp.max(jnp.abs(nested[:, b, l]), axis=(1,), keepdims=True) for l in range(3)]) for b in range(2)]
    )
    self.assertEqual(got_nested.shape, (2, 3, 4, 1, 32))
    np.testing.assert_array_equal(_bits(got_nested), _bits(want_nested))

  def test_codes_store_negative_zero_as_positive_zero(self):
    w = _crafted_weight(np.random.default_rng(2))
    raw, raw_scale = jax.jit(quantizations.quantize_weight_per_channel)(w)
    codes, scale = jax.jit(quantizations.quantize_weight_codes_per_channel)(w)
    raw_bits, code_bits = _bits(raw), _bits(codes)
    self.assertGreater(int(np.sum(raw_bits == _FP8_NEG_ZERO)), 0)
    self.assertEqual(int(np.sum(code_bits == _FP8_NEG_ZERO)), 0)
    np.testing.assert_array_equal(np.where(raw_bits == _FP8_NEG_ZERO, 0, raw_bits), code_bits)
    np.testing.assert_array_equal(_bits(scale), _bits(raw_scale))

  def test_dequantized_codes_match_fake_quantized_weight(self):
    w = _crafted_weight(np.random.default_rng(3))
    fake = jax.jit(quantizations.fake_quantize_weight_per_channel)(w)
    self.assertEqual(int(np.sum(_bits(fake) == _BF16_NEG_ZERO)), 0)

    def dequant(w, canonical):
      if canonical:
        codes, scale = quantizations.quantize_weight_codes_per_channel(w)
      else:
        codes, scale = quantizations.quantize_weight_per_channel(w)
      return quantizations.dequantize_weight_codes_ste(w, codes, scale)

    np.testing.assert_array_equal(_bits(jax.jit(lambda w: dequant(w, True))(w)), _bits(fake))
    raw = _bits(jax.jit(lambda w: dequant(w, False))(w))
    self.assertGreater(int(np.sum(raw == _BF16_NEG_ZERO)), 0)
    self.assertGreater(int(np.sum(raw != _bits(fake))), 0)

  def test_straight_through_gradient_and_fp8_ste_weight_carrier(self):
    rng = np.random.default_rng(4)
    w = _crafted_weight(rng)
    ct = jnp.asarray(rng.standard_normal(w.shape), jnp.bfloat16)

    def via_codes(w):
      codes, scale = quantizations.quantize_weight_codes_per_channel(jax.lax.stop_gradient(w))
      return quantizations.dequantize_weight_codes_ste(w, codes, scale)

    def via_ste_carrier(w):
      codes, scale = quantizations.quantize_weight_codes_per_channel(jax.lax.stop_gradient(w))
      ste = quantizations.dequantize_weight_codes_ste(w, codes, scale, in_vmem=True)
      self.assertIsInstance(ste, quantizations.Fp8SteWeight)
      self.assertEqual(ste.shape, w.shape)
      self.assertEqual(ste.dtype, w.dtype)
      self.assertEqual(ste.ndim, 3)
      return jax.lax.stop_gradient(ste.dequantize()) + (ste.ste - jax.lax.stop_gradient(ste.ste))

    def loss_of(f):
      return lambda w: jnp.sum((f(w) * ct).astype(jnp.float32))

    g_codes = jax.jit(jax.grad(loss_of(via_codes)))(w)
    g_ste = jax.jit(jax.grad(loss_of(via_ste_carrier)))(w)
    g_fake = jax.jit(jax.grad(loss_of(quantizations.fake_quantize_weight_per_channel)))(w)
    np.testing.assert_array_equal(_bits(g_codes), _bits(g_fake))
    np.testing.assert_array_equal(_bits(g_ste), _bits(g_fake))

    spec = P("expert", None, "fsdp")
    ste_spec = quantizations.Fp8SteWeight.pspec(spec)
    self.assertEqual(ste_spec.ste, spec)
    self.assertEqual(ste_spec.codes, spec)
    self.assertEqual(ste_spec.scale, P("expert", None, "fsdp"))
    # Specs shorter than the 3D weight are padded with None.
    self.assertEqual(quantizations.Fp8SteWeight.pspec(P("expert")).scale, P("expert", None, None))

  def test_ste_carrier_dtype_survives_residuals(self):
    carrier = quantizations.Fp8SteWeight(
        jnp.zeros((2, 4, 8), jnp.float32), jnp.ones((2, 4, 8), jnp.float8_e4m3fn), jnp.ones((2, 1, 8)), jnp.float32
    )
    self.assertEqual(carrier.without_ste().dtype, jnp.float32)
    self.assertEqual(carrier.without_ste().astype(jnp.bfloat16).dequantize().dtype, jnp.bfloat16)
    ct = carrier.cotangent(jnp.ones((2, 4, 8), jnp.float32))
    self.assertEqual(jax.tree.structure(ct), jax.tree.structure(carrier))


class ConfigAndValidationTest(parameterized.TestCase):
  """Tests config defaults, base.yml parity, MaxTextConfig/RLConfig validation, alias handling, and M3 rejection."""

  def test_defaults_and_base_yml_parity(self):
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base_yaml = yaml.safe_load(f)
    self.assertEqual(base_yaml["moe_fp8_fake_quant_hoist"], "off")
    self.assertIn("moe_fp8_fake_quant_hoist", config_types.MoEGeneral.model_fields)
    self.assertEqual(_pycfg().moe_fp8_fake_quant_hoist, "off")

  def test_cli_bare_off_and_env_override(self):
    self.assertEqual(_pycfg("moe_fp8_fake_quant_hoist=off").moe_fp8_fake_quant_hoist, "off")
    self.assertEqual(
        _pycfg("moe_fp8_fake_quant_hoist=gather8", fp8_moe_fake_quant=True).moe_fp8_fake_quant_hoist,
        "gather8",
    )
    with mock.patch.dict(os.environ, {"M_MOE_FP8_FAKE_QUANT_HOIST": "absmax"}):
      self.assertEqual(_pycfg(fp8_moe_fake_quant=True).moe_fp8_fake_quant_hoist, "absmax")

  @parameterized.parameters("off", "absmax", "gather8", "gather8_vmem")
  def test_moe_fake_quant_dtype_fp8_alias_works_on_maxtext_and_rl_config(self, mode):
    kwargs = _valid_in_vmem_kwargs(fp8_moe_fake_quant=False, moe_fake_quant_dtype="fp8", moe_fp8_fake_quant_hoist=mode)
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      cfg = cls(**kwargs)
      self.assertTrue(cfg.fp8_moe_fake_quant)
      self.assertEqual(cfg.moe_fp8_fake_quant_hoist, mode)

  @parameterized.named_parameters(
      (
          "no_fake_quant_absmax",
          {"fp8_moe_fake_quant": False, "moe_fp8_fake_quant_hoist": "absmax"},
          "fp8_moe_fake_quant=True",
      ),
      ("unscanned_layers", {"scan_layers": False}, "scan_layers=True"),
      ("pipeline_parallelism", {"ici_pipeline_parallelism": 2}, "no pipeline parallelism"),
      ("gather8_no_sparse", {"sparse_matmul": False, "moe_fp8_fake_quant_hoist": "gather8"}, "sparse_matmul=True"),
      (
          "gather8_two_stage",
          {"moe_fsdp_use_two_stage_all_gather": True, "moe_fp8_fake_quant_hoist": "gather8"},
          "moe_fsdp_use_two_stage_all_gather=False",
      ),
      (
          "gather8_wo_fsdp_on_mlp",
          {"moe_wo_fsdp_on_mlp": True, "custom_mesh_and_rule": "cp-as-ep", "moe_fp8_fake_quant_hoist": "gather8"},
          "moe_wo_fsdp_on_mlp=False",
      ),
      (
          "fold_expert_scale",
          {"moe_fold_expert_scale_into_wo": True, "moe_fp8_fake_quant_hoist": "gather8"},
          "moe_fold_expert_scale_into_wo=False",
      ),
      (
          "gather8_save_fsdp_gathered_weights",
          {"save_fsdp_gathered_weights": True, "moe_fp8_fake_quant_hoist": "gather8"},
          "save_fsdp_gathered_weights=False",
      ),
      (
          "in_vmem_save_fsdp_gathered_weights",
          {"save_fsdp_gathered_weights": True, "moe_fp8_fake_quant_hoist": "gather8_vmem"},
          "save_fsdp_gathered_weights=False",
      ),
      ("in_vmem_gpu", {"hardware": "gpu"}, "TPU or CPU hardware"),
      ("in_vmem_gpu_mp", {"hardware": "gpu_multiprocess"}, "TPU or CPU hardware"),
      ("in_vmem_no_gmm_v2", {"use_gmm_v2": False}, "use_tokamax_gmm=True and use_gmm_v2=True"),
      ("in_vmem_heuristic", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("in_vmem_tail_chunks", {"moe_gmm_v2_tail_chunks": True}, "moe_gmm_v2_tail_chunks=False"),
  )
  def test_rejects_incompatible_settings_on_maxtext_and_rl_config(self, overrides, expected_regex):
    kwargs = _valid_in_vmem_kwargs(**overrides)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.MaxTextConfig(**kwargs)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.RLConfig(**kwargs)

  def test_m3_rejects_hoist(self):
    with self.assertRaisesRegex(ValueError, "moe_fp8_fake_quant_hoist"):
      m3_moe.validate_moe_config(types.SimpleNamespace(num_experts=4, moe_fp8_fake_quant_hoist="gather8_vmem"))

  def test_bad_mode_raises(self):
    with self.assertRaisesRegex(ValueError, "moe_fp8_fake_quant_hoist"):
      config_types.MaxTextConfig(**_valid_in_vmem_kwargs(moe_fp8_fake_quant_hoist="bogus"))
    self.assertEqual(moe.fp8_fake_quant_hoist_mode(types.SimpleNamespace(moe_fp8_fake_quant_hoist="off")), "")


def _skip_if_no_tokamax_vmem_dequant(test_case: absltest.TestCase) -> None:
  """Skips when running against Tokamax <= 0.0.18 without multi-output gmm_fuser / in-VMEM dequant."""
  up_gmm, fuser = megablox_ops.tokamax_gmm_v2, megablox_ops.gmm_fuser
  if up_gmm is None or fuser is None or not hasattr(up_gmm, "FusedOutRefs") or not hasattr(fuser, "gmm_v2_fusible"):
    test_case.skipTest("Requires upstream tokamax > 0.0.18 with multi-output gmm_fuser (FusedOutRefs).")
  try:
    megablox_ops._require_upstream_kwargs(  # pylint: disable=protected-access
        ("dequant_rhs_in_vmem", "rhs_dequant_dtype"),
        getattr(up_gmm, "gmm_v2", None),
        getattr(fuser, "gmm_v2_fusible", None),
    )
  except NotImplementedError as exc:
    test_case.skipTest(str(exc))


class InVmemDequantOpsTest(parameterized.TestCase):
  """Tests runtime Tokamax feature detection and TPU7x AbstractMesh lowering for Fp8SteWeight."""

  def test_fails_fast_when_upstream_tokamax_lacks_in_vmem_dequant(self):
    fake_gmm_v2 = types.SimpleNamespace(
        TileSizes=megablox_ops.tokamax_gmm_v2.TileSizes,
        gmm_v2=lambda lhs, rhs, group_sizes, **kwargs: lhs,
    )

    def legacy_gmm_v2(lhs, rhs, group_sizes, rhs_scale=None):
      del rhs, group_sizes, rhs_scale
      return lhs

    fake_gmm_v2.gmm_v2 = legacy_gmm_v2
    lhs = jnp.zeros((128, 256), jnp.bfloat16)
    rhs = quantizations.Fp8SteWeight(
        jnp.zeros((4, 256, 256), jnp.bfloat16), jnp.zeros((4, 256, 256), jnp.float8_e4m3fn), jnp.ones((4, 1, 256))
    )
    gs = jnp.array([32, 32, 32, 32], jnp.int32)
    with mock.patch.object(megablox_ops, "tokamax_gmm_v2", fake_gmm_v2):
      with self.assertRaisesRegex(NotImplementedError, "dequant_rhs_in_vmem"):
        megablox_ops.gmm(
            lhs,
            rhs,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=(128, 256, 256) * 3,
            use_tokamax_backend=True,
            use_gmm_v2=True,
        )

  def test_tpu7x_lowering_for_fp8_ste_weight_gmm_and_fused_ops(self):
    _skip_if_no_tokamax_vmem_dequant(self)
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(single_mesh):
      # Use distinct emb != mlp != 2*mlp dimensions so any wrong-axis scale broadcast fails loudly.
      emb, mlp = 512, 384
      lhs = jax.ShapeDtypeStruct((256, emb), jnp.bfloat16)

      def carrier(k, n):
        return quantizations.Fp8SteWeight(
            jax.ShapeDtypeStruct((4, k, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, k, n), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4, 1, n), jnp.float32),
        )

      ste_wi, ste_wo = carrier(emb, 2 * mlp), carrier(mlp, emb)
      gs = jax.ShapeDtypeStruct((4,), jnp.int32)
      wi_tiling = (128, 256, 2 * mlp, 128, 256, 256, 128, 256, 256)
      wo_tiling = (128, 384, 256, 128, 256, 384, 128, 256, 256)

      def plain_gmm_loss(x, w, g):
        y = megablox_ops.gmm(
            x,
            w,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wo_tiling,
            use_tokamax_backend=True,
            use_gmm_v2=True,
            use_dlhs_transpose_rhs=True,
        )
        return jnp.sum(y.astype(jnp.float32))

      plain_mlir = (
          jax.jit(jax.value_and_grad(plain_gmm_loss, argnums=(0, 1)))
          .trace(jax.ShapeDtypeStruct((256, mlp), jnp.bfloat16), ste_wo, gs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("gmm_v2", plain_mlir)
      self.assertIn("dequant_rhs_in_vmem", plain_mlir)
      self.assertIn("rhs_contract_dequant", plain_mlir)

      def fused_loss(x, w_in, w_out, g):
        act, gate, up = megablox_ops.gmm_silu(
            x,
            w_in,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wi_tiling,
            return_pre_act=True,
            use_dlhs_transpose_rhs=True,
        )
        out = megablox_ops.gmm_dswiglu(
            act,
            w_out,
            gate,
            up,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wo_tiling,
            use_dlhs_transpose_rhs=True,
        )
        return jnp.sum(out.astype(jnp.float32))

      fused_mlir = (
          jax.jit(jax.value_and_grad(fused_loss, argnums=(0, 1, 2)))
          .trace(lhs, ste_wi, ste_wo, gs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("dequant_rhs_in_vmem", fused_mlir)
      self.assertIn("rhs_contract_dequant", fused_mlir)

      # Non-bfloat16 kernel dtype (e.g. float32): pspec preserves metadata dtype and TPU lowering preserves f32.
      f32_wo = quantizations.Fp8SteWeight(
          jax.ShapeDtypeStruct((4, mlp, emb), jnp.float32),
          jax.ShapeDtypeStruct((4, mlp, emb), jnp.float8_e4m3fn),
          jax.ShapeDtypeStruct((4, 1, emb), jnp.float32),
          dtype=jnp.dtype(jnp.float32),
      )
      f32_mlir = (
          jax.jit(
              lambda x, w, g: megablox_ops.gmm(
                  x,
                  w,
                  g,
                  preferred_element_type=jnp.float32,
                  tiling=wo_tiling,
                  use_tokamax_backend=True,
                  use_gmm_v2=True,
                  use_dlhs_transpose_rhs=True,
              )
          )
          .trace(jax.ShapeDtypeStruct((256, mlp), jnp.bfloat16), f32_wo, gs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("rhs_dequant_dtype", f32_mlir)
      self.assertIn("f32", f32_mlir)

  def test_pspec_preserves_non_bf16_dtype_in_shard_map(self):
    mesh = jax.make_mesh((1,), ("x",))
    carrier = quantizations.Fp8SteWeight(
        jnp.zeros((2, 4, 8), jnp.float32),
        jnp.zeros((2, 4, 8), jnp.float8_e4m3fn),
        jnp.ones((2, 1, 8), jnp.float32),
        dtype=jnp.dtype(jnp.float32),
    )
    out = jax.jit(
        jax.shard_map(
            lambda c: c.codes,
            mesh=mesh,
            in_specs=(quantizations.Fp8SteWeight.pspec(P(), dtype=jnp.dtype(jnp.float32)),),
            out_specs=P(),
            check_vma=False,
        )
    )(carrier)
    self.assertEqual(out.shape, (2, 4, 8))
    with self.assertRaises(ValueError):
      jax.shard_map(
          lambda c: c.codes,
          mesh=mesh,
          in_specs=(quantizations.Fp8SteWeight.pspec(P()),),
          out_specs=P(),
          check_vma=False,
      )(carrier)


_MODEL = {
    "model_name": "qwen3.5-397b-a17b",
    "override_model_config": True,
    "base_num_decoder_layers": _LAYERS,
    "base_emb_dim": _EMB,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 2,
    "head_dim": 32,
    "vocab_size": _VOCAB,
    "base_mlp_dim": _MOE_MLP,
    "base_moe_mlp_dim": _MOE_MLP,
    "num_experts": _EXPERTS,
    "num_experts_per_tok": _TOP_K,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_key_head_dim": 16,
    "gdn_value_head_dim": 16,
    "gdn_chunk_size": 8,
    "use_tokamax_gdn": False,
    "use_mrope": False,
    "max_target_length": _SEQ,
    "max_prefill_predict_length": _SEQ,
    "per_device_batch_size": 0.5,
    "dtype": "bfloat16",
    "weight_dtype": "bfloat16",
    "float32_gate_logits": True,
    "attention": "dot_product",
    "use_tokamax_splash": False,
    "prefuse_moe_weights": True,
    "moe_unsliced_prefused_wi": True,
    "fp8_moe_fake_quant": True,
    "megablox": False,
    "sparse_matmul": True,
    "use_tokamax_gmm": False,
    "use_gmm_v2": False,
    "use_ring_of_experts": True,
    "use_ragged_sort": True,
    "use_custom_sort_vjp": False,
    "ragged_buffer_factor": 2.75,
    "num_moe_token_chunks": 2,
    "moe_ring_pipeline_mode": "software_pipeline",
    "moe_topk_before_ep_all_gather": True,
    "moe_exclude_padding_from_routing": True,
    "custom_mesh_and_rule": "cp-as-ep",
    "ici_fsdp_parallelism": 2,
    "ici_context_parallelism": 2,
    "ici_expert_parallelism": 2,
    "context_parallel_load_balance": False,
    "scan_layers": True,
    "remat_policy": "full",
    "enable_dropout": False,
}


def _model_inputs(batch):
  """Builds packed token inputs and forced routing with unused slots."""
  rng = np.random.default_rng(1234)
  tokens = rng.integers(1, _VOCAB, size=(batch, _SEQ), dtype=np.int32)
  targets = np.roll(tokens, -1, axis=1)
  seg = np.zeros((batch, _SEQ), np.int32)
  pos = np.zeros((batch, _SEQ), np.int32)
  for b in range(batch):
    n_real = _SEQ - (4 + (3 * b) % 10)
    cuts = sorted(rng.choice(np.arange(4, n_real - 3), size=b % 3, replace=False).tolist()) if b % 3 else []
    for i, (s, e) in enumerate(zip([0] + cuts, cuts + [n_real])):
      seg[b, s:e] = i + 1
      pos[b, s:e] = np.arange(e - s)
  mask = (seg != 0).astype(np.float32)
  routing = np.stack(
      [
          np.stack([rng.permutation(_EXPERTS)[:_TOP_K] for _ in range(batch * _SEQ)]).reshape(batch, _SEQ, _TOP_K)
          for _ in range(_LAYERS)
      ],
      axis=2,
  ).astype(np.int32)
  routing[:, ::7, :, _TOP_K - 1] = -1
  return tuple(jnp.asarray(v) for v in (tokens, pos, seg, routing, targets, mask))


def _hlo_census(hlo):
  """Counts fake-quant max all-reduces and 8-bit-float all-gathers inside and outside while loops."""
  comps, cur = {}, None
  for line in hlo.split("\n"):
    m = re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{\s*$", line)
    if m and not line.startswith(" "):
      cur = m.group(1)
      comps[cur] = []
    elif cur is not None:
      comps[cur].append(line)
  max_regions = {c for c, lines in comps.items() if any(re.search(r"\bmaximum\(", x) for x in lines) and len(lines) <= 6}
  calls = {
      c: set(re.findall(r"(?:calls|to_apply|body|condition|branch_computations)=\{?%?([\w.\-]+)", "\n".join(lines)))
      for c, lines in comps.items()
  }
  in_loop, stack = set(), list(set(re.findall(r"body=%?([\w.\-]+)", hlo)))
  while stack:
    c = stack.pop()
    if c not in in_loop:
      in_loop.add(c)
      stack.extend(calls.get(c, ()))
  out = {"max_all_reduce_loop": 0, "max_all_reduce_top": 0, "f8_all_gather_loop": 0}
  for c, lines in comps.items():
    where = "loop" if c in in_loop else "top"
    for line in lines:
      if re.search(r"= .*\ball-reduce(-start)?\(", line):
        ta = re.search(r"to_apply=%?([\w.\-]+)", line)
        if ta and ta.group(1) in max_regions:
          out[f"max_all_reduce_{where}"] += 1
      m = re.search(r"= \(?([a-z0-9]+)\[[0-9,]*\][^=]*?\ball-gather(?:-start)?\(", line)
      if m and where == "loop" and m.group(1) in ("f8e4m3fn", "f16"):
        out["f8_all_gather_loop"] += 1
  return out


class ModelBitIdentityTest(parameterized.TestCase):
  """End-to-end 8-CPU-device shrunk Qwen3.5 bit-identity and HLO census checks."""

  def _run_model(self, mode, **extra):
    """Runs one forward + backward step; returns the bits of loss, logits, grads, params and an HLO census."""
    cfg = _pycfg(**{**_MODEL, **extra}, moe_fp8_fake_quant_hoist=mode)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
    model = maxtext_utils_nnx.create_nnx_sharded_model(abstract_model, create_fn, mesh=mesh)
    batch = int(cfg.per_device_batch_size * jax.device_count())
    inputs = _model_inputs(batch)
    if cfg.shard_mode == ShardMode.EXPLICIT:
      batch_pspec = sharding.logical_to_mesh_axes(
          ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
      )
      batch_sharding = NamedSharding(mesh, batch_pspec)
      routing_sharding = NamedSharding(mesh, P(*batch_pspec, None, None))
      tokens, pos, seg, routing, targets, mask = inputs
      inputs = (
          *(jax.device_put(a, batch_sharding) for a in (tokens, pos, seg)),
          jax.device_put(routing, routing_sharding),
          *(jax.device_put(a, batch_sharding) for a in (targets, mask)),
      )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss_fn(p, tokens, pos, seg, routing, targets, mask):
        logits = nnx.merge(graphdef, p, rest, copy=True)(
            tokens, pos, decoder_segment_ids=seg, forced_routed_experts=routing, enable_dropout=False
        )
        if isinstance(logits, tuple):
          logits = logits[0]
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
        return jnp.sum(nll * mask) / jnp.sum(mask), logits

      compiled = jax.jit(jax.value_and_grad(loss_fn, has_aux=True)).lower(params, *inputs).compile()
      (loss, logits), grads = compiled(params, *inputs)
    arrays = {"loss": _bits(np.asarray(loss, np.float32)), "logits": _bits(logits)}
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
      arrays["grad" + jax.tree_util.keystr(path)] = _bits(leaf)
    for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
      arrays["param" + jax.tree_util.keystr(path)] = _bits(leaf)
    return arrays, _hlo_census(compiled.as_text())

  def test_absmax_and_gather8_bit_identical_to_off(self):
    if jax.device_count() != 8:
      self.skipTest(f"Requires 8 CPU devices (got {jax.device_count()}).")
    ref, ref_census = self._run_model("off")
    self.assertGreater(ref_census["max_all_reduce_loop"], 0)
    self.assertEqual(ref_census["f8_all_gather_loop"], 0)
    self.assertGreater(sum(k.startswith("grad") and "routed_experts" in k for k in ref), 0)

    for mode in ("absmax", "gather8"):
      with self.subTest(mode=mode):
        arrays, census = self._run_model(mode)
        self._assert_bit_identical(ref, arrays, mode)
        self.assertEqual(census["max_all_reduce_loop"], 0)
        self.assertGreater(census["max_all_reduce_top"], 0)
        if mode == "gather8":
          self.assertGreater(census["f8_all_gather_loop"], 0)
        else:
          self.assertEqual(census["f8_all_gather_loop"], 0)

  @parameterized.named_parameters(
      # hardware='cpu' takes jax.lax.ragged_dot, so 'gather8_vmem' falls back to the dense 'gather8' weights.
      (
          "cpu_hardware_gather8_vmem",
          "gather8_vmem",
          {"hardware": "cpu", "megablox": False, "use_tokamax_gmm": True, "use_gmm_v2": True},
      ),
      # Explicit-axis meshes type-check the custom-VJP weight cotangent against the FSDP-sharded parameter.
      (
          "explicit_shard_mode_gather8",
          "gather8",
          {
              "shard_mode": "explicit",
              "ici_fsdp_parallelism": 4,
              "ici_context_parallelism": 1,
              "per_device_batch_size": 1,
          },
      ),
  )
  def test_variant_bit_identical_to_off(self, mode, extra):
    if jax.device_count() != 8:
      self.skipTest(f"Requires 8 CPU devices (got {jax.device_count()}).")
    ref, _ = self._run_model("off", **extra)
    arrays, _ = self._run_model(mode, **extra)
    self._assert_bit_identical(ref, arrays, mode)

  def _assert_bit_identical(self, ref, arrays, label):
    self.assertEqual(sorted(arrays), sorted(ref))
    differing = [k for k in sorted(ref) if not np.array_equal(arrays[k], ref[k])]
    self.assertEmpty(differing, f"{label} differed from off on {differing[:8]}")


@pytest.mark.tpu_only
class InVmemDequantTpuTest(absltest.TestCase):
  """Live TPU parity tests for `moe_fp8_fake_quant_hoist='gather8_vmem'`."""

  def test_tpu_ops_and_routed_moe_vmem_dequant_bit_identical(self):
    if jax.devices()[0].platform != "tpu":
      self.skipTest("Requires TPU devices.")
    _skip_if_no_tokamax_vmem_dequant(self)
    rng = np.random.default_rng(7)
    emb, mlp, experts = 512, 384, 4
    w_wi = jnp.asarray(rng.standard_normal((experts, emb, 2 * mlp)) * 0.02, jnp.bfloat16)
    w_wo = jnp.asarray(rng.standard_normal((experts, mlp, emb)) * 0.02, jnp.bfloat16)
    c_wi, s_wi = quantizations.quantize_weight_codes_per_channel(w_wi)
    c_wo, s_wo = quantizations.quantize_weight_codes_per_channel(w_wo)
    x = jnp.asarray(rng.standard_normal((208, emb)) * 0.1, jnp.bfloat16)
    gs = jnp.array([64, 0, 80, 64], jnp.int32)
    wi_tiling = (128, 256, 2 * mlp, 128, 256, 256, 128, 256, 256)
    wo_tiling_elig = (128, 384, 256, 128, 256, 384, 128, 256, 256)
    wo_tiling_fallback = (128, 384, 256, 128, 128, 384, 128, 256, 256)
    for transpose_dlhs, wo_t in ((True, wo_tiling_elig), (False, wo_tiling_fallback)):
      with self.subTest(transpose_dlhs=transpose_dlhs):

        def run(use_vmem, dlhs_t=transpose_dlhs, t_wo=wo_t):
          def loss(x_in, wi_w, wo_w):
            wi_use = quantizations.dequantize_weight_codes_ste(wi_w, c_wi, s_wi, in_vmem=use_vmem)
            wo_use = quantizations.dequantize_weight_codes_ste(wo_w, c_wo, s_wo, in_vmem=use_vmem)
            act, gate, up = megablox_ops.gmm_silu(
                x_in,
                wi_use,
                gs,
                preferred_element_type=jnp.bfloat16,
                tiling=wi_tiling,
                return_pre_act=True,
                use_dlhs_transpose_rhs=dlhs_t,
            )
            out = megablox_ops.gmm_dswiglu(
                act, wo_use, gate, up, gs, preferred_element_type=jnp.bfloat16, tiling=t_wo, use_dlhs_transpose_rhs=dlhs_t
            )
            return jnp.sum(out.astype(jnp.float32)), out

          return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))(x, w_wi, w_wo)

        (l0, o0), (dx0, dwi0, dwo0) = run(False)
        (l1, o1), (dx1, dwi1, dwo1) = run(True)
        np.testing.assert_array_equal(_bits(l1), _bits(l0))
        for a, b in ((o1, o0), (dx1, dx0), (dwi1, dwi0), (dwo1, dwo0)):
          np.testing.assert_array_equal(_bits(a), _bits(b))

    # Float32 weight dtype fwd+bwd bit-identity with in_vmem=True vs gather8 (covers rhs_contract_scale in DLHS).
    w_wo_f32 = w_wo.astype(jnp.float32)
    c_f32, s_f32 = quantizations.quantize_weight_codes_per_channel(w_wo_f32)
    x_wo = jnp.asarray(rng.standard_normal((208, mlp)) * 0.1, jnp.bfloat16)

    def run_f32_fwd(use_vmem):
      return jax.jit(
          lambda x_in, w_in: megablox_ops.gmm(
              x_in,
              quantizations.dequantize_weight_codes_ste(w_in, c_f32, s_f32, in_vmem=use_vmem),
              gs,
              preferred_element_type=jnp.float32,
              tiling=wo_tiling_elig,
              use_tokamax_backend=True,
              use_gmm_v2=True,
              use_dlhs_transpose_rhs=True,
          )
      )(x_wo, w_wo_f32)

    np.testing.assert_array_equal(
        np.asarray(run_f32_fwd(True)).view(np.uint32), np.asarray(run_f32_fwd(False)).view(np.uint32)
    )

    # Matching f32 activation lets _gmm_bwd run tgmm_v2 (drhs) while covering f32 rhs_contract_scale in dlhs.
    x_wo_f32 = x_wo.astype(jnp.float32)

    def run_f32_bwd(use_vmem):
      def loss(x_in, w_in):
        out = megablox_ops.gmm(
            x_in,
            quantizations.dequantize_weight_codes_ste(w_in, c_f32, s_f32, in_vmem=use_vmem),
            gs,
            preferred_element_type=jnp.float32,
            tiling=wo_tiling_elig,
            use_tokamax_backend=True,
            use_gmm_v2=True,
            use_dlhs_transpose_rhs=True,
        )
        return jnp.sum(out), out

      return jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x_wo_f32, w_wo_f32)

    (lf0, of0), (dxf0, dwf0) = run_f32_bwd(False)
    (lf1, of1), (dxf1, dwf1) = run_f32_bwd(True)
    for a, b in ((lf1, lf0), (of1, of0), (dxf1, dxf0), (dwf1, dwf0)):
      np.testing.assert_array_equal(_bits(a), _bits(b))

    # Fused gmm_dswiglu_bwd with row_scale (_fused_dlhs_contract_with_scale for moe_gmm_fusion_mode='full').
    dout = jnp.asarray(rng.standard_normal((208, emb)) * 0.1, jnp.bfloat16)
    act = jnp.asarray(rng.standard_normal((208, mlp)) * 0.1, jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((208, mlp)) * 0.1, jnp.bfloat16)
    up = jnp.asarray(rng.standard_normal((208, mlp)) * 0.1, jnp.bfloat16)
    row_scale = jnp.asarray(rng.uniform(0.1, 1.0, size=(208,)), jnp.float32)

    def run_dswiglu_bwd_rs(use_vmem):
      return jax.jit(
          lambda w_in: megablox_ops.gmm_dswiglu_bwd(
              dout,
              act,
              gate,
              up,
              quantizations.dequantize_weight_codes_ste(w_in, c_wo, s_wo, in_vmem=use_vmem),
              gs,
              preferred_element_type=jnp.bfloat16,
              tiling=wo_tiling_elig,
              row_scale=row_scale,
              use_dlhs_transpose_rhs=True,
          )
      )(w_wo)

    dg0, du0, dd0, dw0 = run_dswiglu_bwd_rs(False)
    dg1, du1, dd1, dw1 = run_dswiglu_bwd_rs(True)
    self.assertIsNotNone(dd0)
    self.assertIsNotNone(dd1)
    self.assertIsInstance(dw1, quantizations.Fp8SteWeight)
    for a, b in ((dg1, dg0), (du1, du0), (dd1, dd0), (dw1.ste, dw0)):
      np.testing.assert_array_equal(_bits(a), _bits(b))


if __name__ == "__main__":
  absltest.main()
