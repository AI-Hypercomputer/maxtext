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
"""CPU and TPU tests for `moe_fp8_native_fwd`."""

import os
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops as megablox_ops
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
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

_EMB = 256
_MOE_MLP = 256
_SEQ = 32
_VOCAB = 256
_EXPERTS = 8
_TOP_K = 2

_MODEL = {
    "model_name": "qwen3.5-397b-a17b",
    "override_model_config": True,
    "base_num_decoder_layers": 4,
    "base_emb_dim": _EMB,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 2,
    "head_dim": 64,
    "vocab_size": _VOCAB,
    "base_mlp_dim": _MOE_MLP,
    "base_moe_mlp_dim": _MOE_MLP,
    "num_experts": _EXPERTS,
    "num_experts_per_tok": _TOP_K,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_key_head_dim": 32,
    "gdn_value_head_dim": 32,
    "gdn_chunk_size": 16,
    "use_tokamax_gdn": False,
    "use_mrope": False,
    "max_target_length": _SEQ,
    "max_prefill_predict_length": _SEQ,
    "per_device_batch_size": 2,
    "dtype": "bfloat16",
    "weight_dtype": "bfloat16",
    "attention": "dot_product",
    "use_tokamax_splash": False,
    "prefuse_moe_weights": True,
    "moe_unsliced_prefused_wi": True,
    "megablox": False,
    "sparse_matmul": True,
    "fp8_moe_fake_quant": True,
    "moe_fp8_fake_quant_hoist": "gather8",
    "ragged_buffer_factor": -1.0,
    "scan_layers": True,
    "enable_dropout": False,
}

_NATIVE = {
    "moe_fp8_native_fwd": True,
    "use_tokamax_gmm": True,
    "use_gmm_v2": True,
    "use_gmm_v2_heuristic_tiling": False,
    "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
    "wi_tile_fwd_embed_dim": _EMB,
    "wi_tile_fwd_mlp_dim": 2 * _MOE_MLP,
    "wo_tile_fwd_mlp_dim": _MOE_MLP,
    "wo_tile_dlhs_mlp_dim": _MOE_MLP,
}


def _pycfg(**overrides):
  """Returns a pyconfig built from `_MODEL` plus `overrides`."""
  kwargs = {
      "run_name": "fp8_moe_native",
      "enable_checkpointing": False,
      "log_config": False,
      "skip_jax_distributed_system": True,
      **_MODEL,
      **overrides,
  }
  return pyconfig.initialize([os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()], **kwargs)


def _valid_native_kwargs(**overrides):
  """Returns a valid MaxTextConfig/RLConfig kwargs dict for moe_fp8_native_fwd tests."""
  base = {
      "run_name": "fp8_moe_native_cfg",
      "hardware": "tpu",
      "num_experts": _EXPERTS,
      "num_experts_per_tok": _TOP_K,
      "base_emb_dim": _EMB,
      "base_mlp_dim": _MOE_MLP,
      "base_moe_mlp_dim": _MOE_MLP,
      "prefuse_moe_weights": True,
      "moe_unsliced_prefused_wi": True,
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
      "fp8_moe_fake_quant": True,
      "moe_fp8_fake_quant_hoist": "gather8",
      "moe_fp8_native_fwd": True,
      "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
      "wi_tile_fwd_embed_dim": _EMB,
      "wi_tile_fwd_mlp_dim": 2 * _MOE_MLP,
      "wo_tile_fwd_mlp_dim": _MOE_MLP,
      "wo_tile_dlhs_mlp_dim": _MOE_MLP,
  }
  base.update(overrides)
  return base


def _lower_standalone_routed_moe(cfg):
  """Builds a standalone RoutedMoE (outside NNXDecoder scan) and lowers it on CPU."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  rng = np.random.default_rng(0)
  batch = int(cfg.per_device_batch_size * jax.device_count())
  x = jnp.asarray(rng.standard_normal((batch, _SEQ, _EMB)) * 0.1, jnp.bfloat16)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    layer = moe.RoutedMoE(
        num_experts=_EXPERTS,
        num_experts_per_tok=_TOP_K,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=_MOE_MLP,
        weight_dtype=cfg.weight_dtype,
        dtype=cfg.dtype,
        config=cfg,
        rngs=nnx.Rngs(params=0),
    )
    graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
    jax.jit(lambda p, xx: nnx.merge(graphdef, p, rest, copy=True)(xx)[0]).lower(params, x)


class ConfigValidationTest(parameterized.TestCase):
  """Tests MaxTextConfig, RLConfig, base.yml parity, and M3 guards for native FP8 MoE."""

  def test_flags_defined_and_off_by_default(self):
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base = yaml.safe_load(f)
    self.assertIn("moe_fp8_native_fwd", config_types.MoEGeneral.model_fields)
    self.assertIn("moe_fp8_native_fwd", base)
    self.assertFalse(base["moe_fp8_native_fwd"])
    self.assertFalse(_pycfg().moe_fp8_native_fwd)

  def test_accepts_valid_configs_and_alias_on_maxtext_and_rl_config(self):
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      for hoist in ("gather8", "gather8_vmem"):
        cfg = cls(**_valid_native_kwargs(moe_fp8_fake_quant_hoist=hoist))
        self.assertTrue(cfg.moe_fp8_native_fwd)
        self.assertEqual(cfg.moe_fp8_fake_quant_hoist, hoist)
      alias_cfg = cls(**_valid_native_kwargs(fp8_moe_fake_quant=False, moe_fake_quant_dtype="fp8"))
      self.assertTrue(alias_cfg.fp8_moe_fake_quant)
      self.assertTrue(alias_cfg.moe_fp8_native_fwd)
      eval_cfg = cls(
          **_valid_native_kwargs(
              custom_mesh_and_rule_for_eval="pure-fsdp",
              eval_wi_tile_fwd_embed_dim=_EMB,
              eval_wi_tile_fwd_mlp_dim=2 * _MOE_MLP,
              eval_wo_tile_fwd_mlp_dim=_MOE_MLP,
          )
      )
      self.assertTrue(eval_cfg.moe_fp8_native_fwd)

  @parameterized.named_parameters(
      ("cpu", {"hardware": "cpu"}, "hardware='tpu'"),
      ("gpu", {"hardware": "gpu"}, "hardware='tpu'"),
      ("gpu_mp", {"hardware": "gpu_multiprocess"}, "hardware='tpu'"),
      ("no_fake_quant", {"fp8_moe_fake_quant": False}, "fp8_moe_fake_quant=True"),
      ("absmax_hoist", {"moe_fp8_fake_quant_hoist": "absmax"}, "moe_fp8_fake_quant_hoist in"),
      ("no_gmm_v2", {"use_gmm_v2": False}, "use_tokamax_gmm=True and use_gmm_v2=True"),
      ("fusion_none", {"moe_gmm_fusion_mode": "none"}, "moe_gmm_fusion_mode in"),
      ("fusion_swiglu_fwd_only", {"moe_gmm_fusion_mode": "swiglu_fwd"}, "moe_gmm_fusion_mode in"),
      ("heuristic_tiling", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("small_emb_lt_256", {"base_emb_dim": 128, "wi_tile_fwd_embed_dim": 128}, "embed dim >= 256"),
      (
          "small_mlp_lt_256",
          {
              "base_mlp_dim": 128,
              "base_moe_mlp_dim": 128,
              "wi_tile_fwd_mlp_dim": 256,
              "wo_tile_fwd_mlp_dim": 128,
              "wo_tile_dlhs_mlp_dim": 128,
          },
          "MoE MLP dim >= 256",
      ),
      ("wi_tile_too_small", {"wi_tile_fwd_embed_dim": _EMB // 2}, f"wi_tile_fwd_embed_dim={_EMB}"),
      ("wi_tile_too_large", {"wi_tile_fwd_embed_dim": 2 * _EMB}, f"wi_tile_fwd_embed_dim={_EMB}"),
      ("wo_tile_mismatch", {"wo_tile_fwd_mlp_dim": _MOE_MLP // 2}, f"wo_tile_fwd_mlp_dim={_MOE_MLP}"),
      (
          "eval_wi_tile_mismatch",
          {"ici_expert_parallelism": 2, "custom_mesh_and_rule_for_eval": "ep-as-cp"},
          f"eval_wi_tile_fwd_embed_dim={_EMB}",
      ),
      (
          "eval_wo_tile_mismatch",
          {
              "ici_expert_parallelism": 2,
              "custom_mesh_and_rule_for_eval": "ep-as-cp",
              "eval_wi_tile_fwd_embed_dim": _EMB,
              "eval_wi_tile_fwd_mlp_dim": 2 * _MOE_MLP,
          },
          f"eval_wo_tile_fwd_mlp_dim={_MOE_MLP}",
      ),
      (
          "split_wo_k",
          {"ici_tensor_sequence_parallelism": 2, "moe_unsliced_prefused_wi": False},
          "an unsplit MoE MLP dim, wo's K",
      ),
      (
          "split_wi_k",
          {"ici_tensor_parallelism": 2, "moe_unsliced_prefused_wi": False},
          "an unsplit embed dim, wi's K",
      ),
      (
          "chunked_wi_k",
          {
              "num_moe_emb_chunks": 2,
              "ici_expert_parallelism": 2,
              "use_ring_of_experts": True,
              "moe_unsliced_prefused_wi": False,
          },
          "num_moe_emb_chunks=0",
      ),
  )
  def test_native_fwd_requirements_enforced_on_maxtext_and_rl_config(self, overrides, expected_regex):
    kwargs = _valid_native_kwargs(**overrides)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.MaxTextConfig(**kwargs)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.RLConfig(**kwargs)

  def test_m3_rejects_native_flag(self):
    with self.assertRaisesRegex(ValueError, "moe_fp8_native_fwd"):
      m3_moe.validate_moe_config(types.SimpleNamespace(num_experts=4, moe_fp8_native_fwd=True))


def _skip_if_no_tokamax_native_fp8(test_case: absltest.TestCase) -> None:
  """Skips when running against Tokamax <= 0.0.18 without multi-output gmm_fuser / native FP8 LHS quant."""
  up_gmm, fuser = megablox_ops.tokamax_gmm_v2, megablox_ops.gmm_fuser
  if up_gmm is None or fuser is None or not hasattr(up_gmm, "FusedOutRefs") or not hasattr(fuser, "gmm_v2_fusible"):
    test_case.skipTest("Requires upstream tokamax > 0.0.18 with multi-output gmm_fuser (FusedOutRefs).")
  try:
    megablox_ops._require_upstream_kwargs(  # pylint: disable=protected-access
        ("dequant_rhs_in_vmem", "rhs_dequant_dtype", "lhs_quant_block_size", "lhs_f32_scale", "rhs_contract_scale"),
        getattr(up_gmm, "gmm_v2", None),
        getattr(fuser, "gmm_v2_fusible", None),
    )
  except NotImplementedError as exc:
    test_case.skipTest(str(exc))


class RuntimeGuardsAndOpsTest(parameterized.TestCase):
  """Tests outside-scan guards, K-split guards, Tokamax feature detection, and TPU7x lowering."""

  def test_outside_layer_scan_raises(self):
    # Standalone RoutedMoE (no NNXDecoder scan attaching hoisted absmax) must fail fast when native fwd is on.
    with self.assertRaisesRegex(ValueError, "needs the gather8 absmax"):
      _lower_standalone_routed_moe(_pycfg(**_NATIVE))

  def test_fake_quant_gather8_outside_layer_scan_still_lowers(self):
    _lower_standalone_routed_moe(_pycfg())

  def test_native_fwd_k_splits_reads_weight_k_dim(self):
    spec = jax.sharding.PartitionSpec
    mesh_shape = {"expert": 4, "fsdp": 2, "tensor": 2, "tensor_sequence": 1}
    wi, wo = spec("expert", None, "tensor"), spec("expert", "tensor", None)
    self.assertEqual(
        moe.fp8_native_fwd_k_splits(mesh_shape, wi, wo, 0),
        ["wo's K (MoE MLP dim) sharded 2-way over ('tensor',)"],
    )
    self.assertEqual(
        moe.fp8_native_fwd_k_splits(
            mesh_shape,
            spec("expert", ("tensor_sequence", "tensor", "fsdp"), None),
            spec("expert", "tensor_sequence", None),
            2,
        ),
        [
            "wi's K (embed dim) sharded 4-way over ('tensor', 'fsdp')",
            "wi's K in num_moe_emb_chunks=2 chunks",
        ],
    )
    self.assertEmpty(moe.fp8_native_fwd_k_splits({**mesh_shape, "tensor": 1}, wi, wo, 0))
    self.assertEmpty(moe.fp8_native_fwd_k_splits(mesh_shape, spec(), spec("expert"), 0))

  def test_k_split_guard_runs_before_gmms(self):
    cfg = _pycfg(**_NATIVE)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
    model = maxtext_utils_nnx.create_nnx_sharded_model(abstract_model, create_fn, mesh=mesh)
    batch = int(cfg.per_device_batch_size * jax.device_count())
    tokens = jnp.ones((batch, _SEQ), jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(_SEQ, dtype=jnp.int32), (batch, _SEQ))
    seg = jnp.ones((batch, _SEQ), jnp.int32)
    with mock.patch.object(moe, "fp8_native_fwd_k_splits", return_value=["wo's K split for test"]) as k_splits:
      with self.assertRaisesRegex(ValueError, "one scale over the whole K dim.*wo's K split for test"):
        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          graphdef, params, rest = nnx.split(model, nnx.Param, ...)
          jax.jit(
              lambda p: nnx.merge(graphdef, p, rest, copy=True)(
                  tokens, pos, decoder_segment_ids=seg, enable_dropout=False
              )
          ).lower(params)
    self.assertTrue(k_splits.called)

  def test_carrier_dequantize_bit_matches_gather8(self):
    rng = np.random.default_rng(0)
    weight = jnp.asarray(rng.standard_normal((4, 64, 32)) * 0.02, jnp.bfloat16)
    codes, scale = quantizations.quantize_weight_codes_per_channel(weight)
    carrier = quantizations.dequantize_weight_codes_ste(weight, codes, scale, native=True, vmem_dlhs=False)
    self.assertTrue(carrier.native)
    self.assertFalse(carrier.vmem_dlhs)
    gather8 = quantizations.dequantize_weight_codes_ste(weight, codes, scale)
    np.testing.assert_array_equal(np.asarray(carrier.dequantize()).view(np.uint16), np.asarray(gather8).view(np.uint16))

  def test_fails_fast_when_tokamax_lacks_native_fp8_lhs_quant_kwargs(self):
    _skip_if_no_tokamax_native_fp8(self)

    def legacy_gmm_v2(lhs, rhs, group_sizes, rhs_scale=None):
      del rhs, group_sizes, rhs_scale
      return lhs

    fake_gmm_v2 = types.SimpleNamespace(
        TileSizes=megablox_ops.tokamax_gmm_v2.TileSizes,
        FusedOutRefs=megablox_ops.tokamax_gmm_v2.FusedOutRefs,
        gmm_v2=legacy_gmm_v2,
    )
    lhs = jnp.zeros((128, 256), jnp.bfloat16)
    rhs = quantizations.Fp8SteWeight(
        jnp.zeros((4, 256, 256), jnp.bfloat16),
        jnp.zeros((4, 256, 256), jnp.float8_e4m3fn),
        jnp.ones((4, 1, 256), jnp.float32),
        native=True,
    )
    gs = jnp.array([32, 32, 32, 32], jnp.int32)
    with mock.patch.object(megablox_ops, "tokamax_gmm_v2", fake_gmm_v2):
      with self.assertRaisesRegex(NotImplementedError, "lhs_quant_block_size"):
        megablox_ops.gmm_silu(lhs, rhs, gs, tiling=(128, 256, 256) * 3)
      with self.assertRaisesRegex(NotImplementedError, "lhs_quant_block_size"):
        megablox_ops.gmm(lhs, rhs, gs, tiling=(128, 256, 256) * 3, use_tokamax_backend=True, use_gmm_v2=True)

  def test_fails_fast_on_non_fp8_e4m3_tpu_generation(self):
    fake_v6e = types.SimpleNamespace(chip_version="v6e", is_matmul_supported=lambda a, b: False)
    with mock.patch.object(megablox_ops.pltpu, "get_tpu_info", return_value=fake_v6e):
      with self.assertRaisesRegex(NotImplementedError, "float8_e4m3fn x float8_e4m3fn"):
        megablox_ops._require_native_fp8_matmul_support("gmm_silu")  # pylint: disable=protected-access

  def test_native_ops_forward_exact_lhs_quant_kwargs_to_tokamax(self):
    _skip_if_no_tokamax_native_fp8(self)
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    recorded: list[tuple[str, dict]] = []
    orig_fusible = megablox_ops.gmm_fuser.gmm_v2_fusible
    orig_call_v2 = megablox_ops._call_gmm_v2  # pylint: disable=protected-access

    def spy_fusible(*args, **kwargs):
      recorded.append(("gmm_v2_fusible", kwargs))
      return orig_fusible(*args, **kwargs)

    def spy_call_v2(*args, **kwargs):
      recorded.append(("_call_gmm_v2", kwargs))
      return orig_call_v2(*args, **kwargs)

    megablox_ops._jitted_fused_gmm_silu.cache_clear()  # pylint: disable=protected-access
    megablox_ops._jitted_fused_gmm.cache_clear()  # pylint: disable=protected-access
    with (
        jax.sharding.use_abstract_mesh(single_mesh),
        mock.patch.object(megablox_ops.gmm_fuser, "gmm_v2_fusible", side_effect=spy_fusible),
        mock.patch.object(megablox_ops, "_call_gmm_v2", side_effect=spy_call_v2),
    ):
      emb, mlp = 512, 384
      lhs = jax.ShapeDtypeStruct((256, emb), jnp.bfloat16)
      wi = quantizations.Fp8SteWeight(
          jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.bfloat16),
          jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.float8_e4m3fn),
          jax.ShapeDtypeStruct((4, 1, 2 * mlp), jnp.float32),
          native=True,
      )
      wo = quantizations.Fp8SteWeight(
          jax.ShapeDtypeStruct((4, mlp, emb), jnp.bfloat16),
          jax.ShapeDtypeStruct((4, mlp, emb), jnp.float8_e4m3fn),
          jax.ShapeDtypeStruct((4, 1, emb), jnp.float32),
          native=True,
      )
      gs = jax.ShapeDtypeStruct((4,), jnp.int32)
      wi_tiling = (128, emb, 2 * mlp, 128, 256, 256, 128, 256, 256)
      wo_tiling = (128, mlp, 256, 128, 256, mlp, 128, 256, 256)

      def run_ops(x, w1, w2, g):
        act, gate, up = megablox_ops.gmm_silu(x, w1, g, tiling=wi_tiling, return_pre_act=True)
        return megablox_ops.gmm_dswiglu(act, w2, gate, up, g, tiling=wo_tiling)

      jax.jit(run_ops).trace(lhs, wi, wo, gs)
    self.assertLen(recorded, 2)
    for name, kw in recorded:
      with self.subTest(callee=name):
        ukw = kw if name == "gmm_v2_fusible" else kw["upstream_kwargs"]
        self.assertTrue(kw["maybe_quantize_lhs"])
        self.assertEqual(ukw["lhs_quant_block_size"], 0)
        self.assertTrue(ukw["lhs_f32_scale"])
        self.assertEqual(ukw["acc_dtype"], jnp.float32)

  def test_upstream_gmm_v2_full_k_lhs_quant_requires_single_k_tile(self):
    _skip_if_no_tokamax_native_fp8(self)
    up_gmm = megablox_ops.tokamax_gmm_v2
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(single_mesh):
      lhs = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
      rhs = jax.ShapeDtypeStruct((4, 512, 384), jnp.float8_e4m3fn)
      rhs_scale = jax.ShapeDtypeStruct((4, 1, 1, 384), jnp.float32)
      gs = jax.ShapeDtypeStruct((4,), jnp.int32)
      go = jax.ShapeDtypeStruct((1,), jnp.int32)

      def make(tile_k):
        return up_gmm.make_gmm_configs(
            lhs,
            rhs,
            rhs_scale,
            None,
            None,
            gs,
            go,
            tile_info=up_gmm.TileSizes(tile_m=128, tile_k=tile_k, tile_n=384, bucket_base=128),
            vmem_limit_bytes=None,
            out_dtype=jnp.bfloat16,
            acc_dtype=jnp.float32,
            maybe_quantize_lhs=True,
            zero_initialize=True,
            lhs_quant_block_size=0,
            lhs_f32_scale=True,
        )

      self.assertEqual(make(512).lhs_cfgs.quant_block_size, 512)
      for bad_tile_k in (256, 1024):
        with self.assertRaisesRegex(NotImplementedError, "tile_k == size_k"):
          make(bad_tile_k)

  @parameterized.named_parameters(
      ("xla_dlhs", False, False),
      ("native_dlhs", True, False),
      ("native_dlhs_transpose_wo_drhs", True, True),
  )
  def test_tpu7x_lowering_for_native_fp8_fwd_and_bwd(self, vmem_dlhs, transpose_wo_drhs):
    _skip_if_no_tokamax_native_fp8(self)
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(single_mesh):
      # Distinct emb != mlp != 2*mlp so any wrong-axis scale fails loudly.
      emb, mlp = 512, 384
      lhs = jax.ShapeDtypeStruct((256, emb), jnp.bfloat16)

      def carrier(k, n):
        return quantizations.Fp8SteWeight(
            jax.ShapeDtypeStruct((4, k, n), jnp.bfloat16),
            jax.ShapeDtypeStruct((4, k, n), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4, 1, n), jnp.float32),
            native=True,
            vmem_dlhs=vmem_dlhs,
        )

      wi, wo = carrier(emb, 2 * mlp), carrier(mlp, emb)
      wo_t_anchor = jax.ShapeDtypeStruct((4, emb, mlp), jnp.bfloat16)
      gs = jax.ShapeDtypeStruct((4,), jnp.int32)
      wi_tiling = (128, emb, 2 * mlp, 128, 256, 256, 128, 256, 256)
      wo_tiling = (128, mlp, 256, 128, 256, mlp, 128, 256, 256)

      def loss_fn(x, wi_w, wo_w, wo_ta, g):
        act, gate, up = megablox_ops.gmm_silu(
            x,
            wi_w,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wi_tiling,
            return_pre_act=True,
            use_dlhs_transpose_rhs=True,
        )
        out = megablox_ops.gmm_dswiglu(
            act,
            wo_w,
            gate,
            up,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wo_tiling,
            use_dlhs_transpose_rhs=True,
            rhs_transposed_anchor=wo_ta if transpose_wo_drhs else None,
        )
        return jnp.sum(out.astype(jnp.float32))

      mlir = (
          jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3)))
          .trace(lhs, wi, wo, wo_t_anchor, gs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("lhs_f32_scale", mlir)
      if vmem_dlhs:
        self.assertIn("rhs_contract_dequant", mlir)
      else:
        self.assertNotIn("rhs_contract_dequant", mlir)
      if transpose_wo_drhs:
        self.assertIn(f"tensor<4x{emb}x{mlp}xbf16>", mlir)

  @parameterized.named_parameters(
      ("swiglu_fwd_bwd", "swiglu_fwd_bwd", False),
      ("full_transpose_wo_drhs", "full", True),
  )
  def test_tpu7x_routed_moe_lowering_for_native_fp8(self, fusion_mode, transpose_wo_drhs):
    _skip_if_no_tokamax_native_fp8(self)
    cfg = _pycfg(
        **{
            **_NATIVE,
            "base_emb_dim": 1024,
            "wi_tile_fwd_embed_dim": 1024,
            "moe_fp8_fake_quant_hoist": "gather8_vmem",
            "moe_gmm_fusion_mode": fusion_mode,
            "moe_gmm_v2_dlhs_transpose_rhs": True,
            "moe_transpose_wo_drhs": transpose_wo_drhs,
            "use_ring_of_experts": True,
            "use_ragged_sort": True,
            "ici_fsdp_parallelism": 2,
            "ici_expert_parallelism": 2,
            "custom_mesh_and_rule": "cp-as-ep",
            "per_device_batch_size": 1,
        }
    )
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    axis_sizes = {a: 1 for a in cfg.mesh_axes} | {"fsdp": 2, "expert": 2}
    mesh = jax.sharding.AbstractMesh(
        tuple(axis_sizes.values()),
        tuple(axis_sizes),
        axis_types=(AxisType.Auto,) * len(axis_sizes),
        abstract_device=tpu_dev,
    )
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      abstract_layer = nnx.eval_shape(
          lambda: moe.RoutedMoE(
              num_experts=_EXPERTS,
              num_experts_per_tok=_TOP_K,
              mesh=mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=_MOE_MLP,
              weight_dtype=cfg.weight_dtype,
              dtype=cfg.dtype,
              config=cfg,
              rngs=nnx.Rngs(params=0),
          )
      )
    graphdef, abs_params, rest = nnx.split(abstract_layer, nnx.Param, ...)
    param_shardings = sharding.nnx_construct_named_sharding(abs_params, mesh)
    abstract_params = jax.tree.map(
        lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s), abs_params, param_shardings
    )
    x = jax.ShapeDtypeStruct((4, _SEQ, 1024), jnp.bfloat16)

    def loss_fn(p, xx):
      layer = nnx.merge(graphdef, p, rest, copy=True)
      per_weight = {
          "wi": jnp.max(jnp.abs(jax.lax.stop_gradient(layer.wi[...].astype(cfg.dtype))), axis=1, keepdims=True),
          "wo": jnp.max(jnp.abs(jax.lax.stop_gradient(layer.wo[...].astype(cfg.dtype))), axis=1, keepdims=True),
      }
      with moe.fp8_hoisted_absmax_attached(layer, [()], [per_weight]):
        out, lb_loss, _ = layer(xx)
      return jnp.sum(out.astype(jnp.float32)) + (0.0 if lb_loss is None else lb_loss.astype(jnp.float32))

    with jax.sharding.use_abstract_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      mlir = jax.jit(jax.value_and_grad(loss_fn)).trace(abstract_params, x).lower(lowering_platforms=("tpu",)).as_text()
      self.assertIn("lhs_f32_scale", mlir)
      self.assertIn("rhs_contract_dequant", mlir)


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class NativeFp8TpuTest(parameterized.TestCase):
  """Live TPU parity tests for `moe_fp8_native_fwd`."""

  def test_tpu7x_ops_parity_with_jax_fp8_reference(self):
    if jax.devices()[0].platform != "tpu":
      self.skipTest("Requires TPU devices.")
    _skip_if_no_tokamax_native_fp8(self)
    rng = np.random.default_rng(11)
    emb, mlp, experts = 512, 384, 4
    w_wi = jnp.asarray(rng.standard_normal((experts, emb, 2 * mlp)) * 0.02, jnp.bfloat16)
    w_wo = jnp.asarray(rng.standard_normal((experts, mlp, emb)) * 0.02, jnp.bfloat16)
    c_wi, s_wi = quantizations.quantize_weight_codes_per_channel(w_wi)
    c_wo, s_wo = quantizations.quantize_weight_codes_per_channel(w_wo)
    x = jnp.asarray(rng.standard_normal((256, emb)) * 0.2, jnp.bfloat16)
    gs = jnp.array([64, 64, 64, 64], jnp.int32)
    wi_tiling = (128, emb, 2 * mlp, 128, 256, 256, 128, 256, 256)
    wo_tiling = (128, mlp, 256, 128, 256, mlp, 128, 256, 256)

    def ref_q_row(a):
      qmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
      a_f32 = a.astype(jnp.float32)
      absmax = jnp.max(jnp.abs(a_f32), axis=-1, keepdims=True)
      s = jnp.maximum(absmax, 1e-12) / qmax
      return (a_f32 / s).astype(jnp.float8_e4m3fn), s

    def ref_wi(x_in):
      with jax.default_matmul_precision("highest"):
        qx, sx = ref_q_row(x_in)
        wi_f32 = c_wi.astype(jnp.float32) * s_wi
        parts = [
            jnp.matmul(qx[i * 64 : (i + 1) * 64].astype(jnp.float32) * sx[i * 64 : (i + 1) * 64], wi_f32[i])
            for i in range(4)
        ]
        g, u = jnp.split(jnp.concatenate(parts, axis=0), 2, axis=-1)
        act = (g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16)
        return g.astype(jnp.bfloat16), u.astype(jnp.bfloat16), act

    def ref_wo(act_in):
      with jax.default_matmul_precision("highest"):
        qa, sa = ref_q_row(act_in)
        wo_f32 = c_wo.astype(jnp.float32) * s_wo
        outs = [
            jnp.matmul(qa[i * 64 : (i + 1) * 64].astype(jnp.float32) * sa[i * 64 : (i + 1) * 64], wo_f32[i])
            for i in range(4)
        ]
        return jnp.concatenate(outs, axis=0).astype(jnp.bfloat16)

    def run_native(vmem_dlhs):
      def loss(x_in, wi_w, wo_w):
        wi_use = quantizations.dequantize_weight_codes_ste(wi_w, c_wi, s_wi, native=True, vmem_dlhs=vmem_dlhs)
        wo_use = quantizations.dequantize_weight_codes_ste(wo_w, c_wo, s_wo, native=True, vmem_dlhs=vmem_dlhs)
        act, gate, up = megablox_ops.gmm_silu(
            x_in,
            wi_use,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=wi_tiling,
            return_pre_act=True,
            use_dlhs_transpose_rhs=True,
        )
        out = megablox_ops.gmm_dswiglu(
            act, wo_use, gate, up, gs, preferred_element_type=jnp.bfloat16, tiling=wo_tiling, use_dlhs_transpose_rhs=True
        )
        return jnp.sum(out.astype(jnp.float32)), (out, act, gate, up)

      return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))(x, w_wi, w_wo)

    (_, (o_xla, _, _, _)), g_xla = run_native(False)
    (_, (o_vmem, act_vmem, gate_vmem, up_vmem)), g_vmem = run_native(True)
    # XLA-dequant vs VMEM-dequant DLHS share the same forward and are bit-identical in backward.
    for a, b in ((o_vmem, o_xla), *zip(g_vmem, g_xla)):
      np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))

    g_ref, u_ref, act_ref = jax.jit(ref_wi)(x)
    o_wo_fed = jax.jit(ref_wo)(act_vmem)
    o_full_ref = jax.jit(ref_wo)(act_ref)

    def _rel_l2(got, want):
      g_f, w_f = np.asarray(got, np.float32), np.asarray(want, np.float32)
      return float(np.linalg.norm(g_f - w_f) / np.linalg.norm(w_f))

    diffs = {
        "gate": _rel_l2(gate_vmem, g_ref),
        "up": _rel_l2(up_vmem, u_ref),
        "act": _rel_l2(act_vmem, act_ref),
        "wo_fed": _rel_l2(o_vmem, o_wo_fed),
        "full": _rel_l2(o_vmem, o_full_ref),
    }
    limits = {"gate": 5e-3, "up": 5e-3, "act": 1e-2, "wo_fed": 5e-3}
    for stage, limit in limits.items():
      self.assertLess(diffs[stage], limit, f"stage={stage} exceeded {limit}: {diffs}")


if __name__ == "__main__":
  absltest.main()
