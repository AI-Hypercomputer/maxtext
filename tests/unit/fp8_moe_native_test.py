# Copyright 2023–2027 Google LLC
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
  """Builds an abstract standalone RoutedMoE (outside NNXDecoder scan) and lowers it on CPU without allocating weights."""
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
  batch = int(cfg.per_device_batch_size * jax.device_count())
  x = jax.ShapeDtypeStruct((batch, _SEQ, _EMB), jnp.bfloat16)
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
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    jax.jit(lambda p, xx: nnx.merge(graphdef, p, rest, copy=True)(xx)[0]).lower(abstract_params, x)


class ConfigValidationTest(parameterized.TestCase):
  """Tests MaxTextConfig, RLConfig, base.yml parity, and M3 guards for native FP8 MoE."""

  def test_flags_defined_and_off_by_default(self):
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base = yaml.safe_load(f)
    for flag, expected in (
        ("moe_fp8_native_fwd", False),
        ("moe_fp8_native_fwd_lhs_block_size", 0),
        ("moe_fp8_native_fwd_lhs_f32_scale", True),
        ("moe_fp8_native_fwd_acc_dtype", "float32"),
    ):
      self.assertIn(flag, config_types.MoEGeneral.model_fields)
      self.assertIn(flag, base)
      self.assertEqual(base[flag], expected)
    cfg = _pycfg()
    self.assertFalse(cfg.moe_fp8_native_fwd)
    self.assertEqual(cfg.moe_fp8_native_fwd_lhs_block_size, 0)
    self.assertTrue(cfg.moe_fp8_native_fwd_lhs_f32_scale)
    self.assertEqual(cfg.moe_fp8_native_fwd_acc_dtype, "float32")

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

  def test_tp_as_ep_validation_on_maxtext_config(self):
    tp_as_ep_cfg = config_types.MaxTextConfig(
        **_valid_native_kwargs(custom_mesh_and_rule="tp-as-ep", ici_tensor_parallelism=2)
    )
    self.assertTrue(tp_as_ep_cfg.moe_fp8_native_fwd)
    with self.assertRaisesRegex(ValueError, "embed dim >= 256"):
      config_types.MaxTextConfig(
          **_valid_native_kwargs(
              custom_mesh_and_rule="tp-as-ep",
              ici_tensor_parallelism=2,
              base_emb_dim=128,
              wi_tile_fwd_embed_dim=128,
          )
      )
    with self.assertRaisesRegex(ValueError, "ici_tensor_sequence_parallelism=-1"):
      config_types.MaxTextConfig(
          **_valid_native_kwargs(
              custom_mesh_and_rule="tp-as-ep",
              ici_tensor_parallelism=2,
              ici_fsdp_parallelism=1,
              ici_tensor_sequence_parallelism=-1,
              moe_unsliced_prefused_wi=False,
          )
      )

  @parameterized.named_parameters(
      ("cpu", {"hardware": "cpu"}, "hardware='tpu'"),
      ("gpu", {"hardware": "gpu"}, "hardware='tpu'"),
      ("gpu_mp", {"hardware": "gpu_multiprocess"}, "hardware='tpu'"),
      ("no_fake_quant", {"fp8_moe_fake_quant": False}, "fp8_moe_fake_quant=True"),
      ("quantized_weight_dtype", {"weight_dtype": "float8_e4m3fn"}, "an unquantized weight_dtype"),
      ("mtp_num_layers_nonzero", {"mtp_num_layers": 1}, "mtp_num_layers=0"),
      ("absmax_hoist", {"moe_fp8_fake_quant_hoist": "absmax"}, "moe_fp8_fake_quant_hoist in"),
      ("no_gmm_v2", {"use_gmm_v2": False}, "use_tokamax_gmm=True and use_gmm_v2=True"),
      ("fusion_none", {"moe_gmm_fusion_mode": "none"}, "moe_gmm_fusion_mode in"),
      ("fusion_swiglu_fwd_only", {"moe_gmm_fusion_mode": "swiglu_fwd"}, "moe_gmm_fusion_mode in"),
      ("heuristic_tiling", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("small_emb_lt_256", {"base_emb_dim": 128, "wi_tile_fwd_embed_dim": 128}, "embed dim >= 256"),
      (
          "small_moe_expert_input_dim",
          {"moe_expert_input_dim": 128, "wi_tile_fwd_embed_dim": 128},
          "embed dim >= 256",
      ),
      (
          "dcn_split_wi_k",
          {"num_slices": 2, "dcn_tensor_parallelism": 2, "moe_unsliced_prefused_wi": False},
          "dcn_tensor_parallelism=2",
      ),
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
          "auto_split_wo_k",
          {
              "ici_fsdp_parallelism": 1,
              "ici_tensor_sequence_parallelism": -1,
              "moe_unsliced_prefused_wi": False,
          },
          "ici_tensor_sequence_parallelism=-1",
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
      (
          "custom_physical_axis_split_wi_k",
          {
              "mesh_axes": ["data", "fsdp", "custom_k", "expert"],
              "ici_parallelism": [1, 1, 2, 1],
              "dcn_parallelism": [1, 1, 1, 1],
              "logical_axis_rules": [["activation_embed_moe", "custom_k"]],
          },
          "ici_custom_k_parallelism=2",
      ),
      (
          "custom_physical_axis_unsharded_small_emb",
          {
              "mesh_axes": ["data", "fsdp", "custom_k", "expert"],
              "ici_parallelism": [1, -1, 1, 1],
              "dcn_parallelism": [1, 1, 1, 1],
              "logical_axis_rules": [["activation_embed_moe", "custom_k"]],
              "base_emb_dim": 128,
              "wi_tile_fwd_embed_dim": 128,
          },
          "embed dim >= 256",
      ),
  )
  def test_native_fwd_requirements_enforced_on_maxtext_and_rl_config(self, overrides, expected_regex):
    kwargs = _valid_native_kwargs(**overrides)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.MaxTextConfig(**kwargs)
    with self.assertRaisesRegex(ValueError, expected_regex):
      config_types.RLConfig(**kwargs)

  def test_m3_rejects_native_flag(self):
    for field, val in (
        ("moe_fp8_native_fwd", True),
        ("moe_fp8_native_fwd_lhs_block_size", 512),
        ("moe_fp8_native_fwd_lhs_f32_scale", False),
        ("moe_fp8_native_fwd_acc_dtype", "bfloat16"),
    ):
      with self.subTest(field=field):
        with self.assertRaisesRegex(ValueError, field):
          m3_moe.validate_moe_config(types.SimpleNamespace(num_experts=4, **{field: val}))

  def test_lhs_block_size_scale_and_acc_dtype_validation(self):
    for bad_bs in (-128, -1, 1, 64, 100, True, "512"):
      with self.subTest(bad_bs=bad_bs):
        with self.assertRaises(ValueError):
          config_types.MaxTextConfig(**_valid_native_kwargs(moe_fp8_native_fwd_lhs_block_size=bad_bs))
    for bad_acc in ("float16", "bf16", "fp32"):
      with self.subTest(bad_acc=bad_acc):
        with self.assertRaises(ValueError):
          config_types.MaxTextConfig(**_valid_native_kwargs(moe_fp8_native_fwd_acc_dtype=bad_acc))
    # Valid tuning knobs are ignored when moe_fp8_native_fwd=False (default-off neutrality).
    off_cfg = config_types.MaxTextConfig(
        **_valid_native_kwargs(
            moe_fp8_native_fwd=False,
            moe_fp8_native_fwd_lhs_block_size=512,
            moe_fp8_native_fwd_lhs_f32_scale=False,
            moe_fp8_native_fwd_acc_dtype="bfloat16",
            wi_tile_fwd_embed_dim=128,
        )
    )
    self.assertFalse(off_cfg.moe_fp8_native_fwd)
    self.assertEqual(off_cfg.moe_fp8_native_fwd_lhs_block_size, 512)

  def test_block_wise_lhs_allows_multi_k_tiles_on_maxtext_and_rl_config(self):
    # Qwen3.8-2.4T-like geometry (emb=8192, mlp=2048) with 512-col BF16 scaling and multi-K tiles (no FP8 dispatch).
    q24t = _valid_native_kwargs(
        base_emb_dim=8192,
        base_mlp_dim=2048,
        base_moe_mlp_dim=2048,
        moe_fp8_native_fwd_lhs_block_size=512,
        moe_fp8_native_fwd_lhs_f32_scale=False,
        moe_fp8_native_fwd_acc_dtype="bfloat16",
        wi_tile_fwd_embed_dim=2048,
        wi_tile_fwd_mlp_dim=4096,
        wo_tile_fwd_mlp_dim=1024,
        wo_tile_dlhs_mlp_dim=2048,
    )
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      cfg = cls(**q24t)
      self.assertEqual(cfg.moe_fp8_native_fwd_lhs_block_size, 512)
      self.assertFalse(cfg.moe_fp8_native_fwd_lhs_f32_scale)
      self.assertEqual(cfg.moe_fp8_native_fwd_acc_dtype, "bfloat16")
      # dim < lhs_block_size stays valid with a single full-K tile.
      small_cfg = cls(**_valid_native_kwargs(moe_fp8_native_fwd_lhs_block_size=512))
      self.assertEqual(small_cfg.wi_tile_fwd_embed_dim, _EMB)
      # Separate eval rules accept valid multi-K tiles too.
      eval_cfg = cls(
          **{
              **q24t,
              "custom_mesh_and_rule_for_eval": "pure-fsdp",
              "eval_wi_tile_fwd_embed_dim": 4096,
              "eval_wi_tile_fwd_mlp_dim": 4096,
              "eval_wo_tile_fwd_mlp_dim": 1024,
          }
      )
      self.assertEqual(eval_cfg.eval_wi_tile_fwd_embed_dim, 4096)
    # Multi-K tile must divide dim and be a multiple of moe_fp8_native_fwd_lhs_block_size.
    for overrides, expected_regex in (
        ({"wi_tile_fwd_embed_dim": 256}, "wi_tile_fwd_embed_dim=8192 or dividing 8192 as a multiple of.*512"),
        ({"wi_tile_fwd_embed_dim": 3072}, "wi_tile_fwd_embed_dim=8192 or dividing 8192 as a multiple of.*512"),
        ({"wo_tile_fwd_mlp_dim": 256}, "wo_tile_fwd_mlp_dim=2048 or dividing 2048 as a multiple of.*512"),
        (
            {
                "custom_mesh_and_rule_for_eval": "pure-fsdp",
                "eval_wi_tile_fwd_embed_dim": 256,
                "eval_wi_tile_fwd_mlp_dim": 4096,
                "eval_wo_tile_fwd_mlp_dim": 1024,
            },
            "eval_wi_tile_fwd_embed_dim=8192 or dividing 8192 as a multiple of.*512",
        ),
    ):
      with self.subTest(overrides=overrides):
        for cls in (config_types.MaxTextConfig, config_types.RLConfig):
          with self.assertRaisesRegex(ValueError, expected_regex):
            cls(**{**q24t, **overrides})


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
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
    batch = int(cfg.per_device_batch_size * jax.device_count())
    tokens = jax.ShapeDtypeStruct((batch, _SEQ), jnp.int32)
    pos = jax.ShapeDtypeStruct((batch, _SEQ), jnp.int32)
    seg = jax.ShapeDtypeStruct((batch, _SEQ), jnp.int32)
    with mock.patch.object(moe, "fp8_native_fwd_k_splits", return_value=["wo's K split for test"]) as k_splits:
      with self.assertRaisesRegex(ValueError, "one scale over the whole K dim.*wo's K split for test"):
        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          graphdef, abs_state = nnx.split(abstract_model)
          jax.jit(
              lambda s, t, p, g: nnx.merge(graphdef, s, copy=True)(t, p, decoder_segment_ids=g, enable_dropout=False)
          ).lower(abs_state, tokens, pos, seg)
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
    fake_tpu7x = types.SimpleNamespace(chip_version="tpu7x", mxu_column_size=256, is_matmul_supported=lambda a, b: True)
    with mock.patch.object(megablox_ops.pltpu, "get_tpu_info", return_value=fake_tpu7x):
      with self.assertRaisesRegex(ValueError, "contracting dim K >= 256"):
        megablox_ops._require_native_fp8_matmul_support("gmm_silu", k_dim=128)  # pylint: disable=protected-access

  def _trace_native_ops_kwargs(self, run_fn, *trace_args) -> list[tuple[str, dict[str, object]]]:
    """Traces `run_fn` on an abstract single-core TPU7x mesh and records Tokamax GMM kwargs."""
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    recorded: list[tuple[str, dict[str, object]]] = []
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
      jax.jit(run_fn).trace(*trace_args)
    return recorded

  def _lower_routed_moe_tpu7x_mlir(self, cfg, intermediate_dim: int) -> str:
    """Lowers `RoutedMoE` forward and backward under an abstract TPU7x mesh and returns StableHLO text."""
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
              intermediate_dim=intermediate_dim,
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
    x = jax.ShapeDtypeStruct((4, _SEQ, cfg.base_emb_dim), jnp.bfloat16)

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
      return jax.jit(jax.value_and_grad(loss_fn)).trace(abstract_params, x).lower(lowering_platforms=("tpu",)).as_text()

  def test_native_ops_forward_exact_lhs_quant_kwargs_to_tokamax(self):
    _skip_if_no_tokamax_native_fp8(self)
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

    recorded = self._trace_native_ops_kwargs(run_ops, lhs, wi, wo, gs)
    self.assertLen(recorded, 2)
    for name, kw in recorded:
      with self.subTest(callee=name):
        ukw = kw if name == "gmm_v2_fusible" else kw["upstream_kwargs"]
        self.assertTrue(kw["maybe_quantize_lhs"])
        self.assertEqual(ukw["lhs_quant_block_size"], 0)
        self.assertTrue(ukw["lhs_f32_scale"])
        self.assertEqual(ukw["acc_dtype"], jnp.float32)

  def test_native_ops_forward_custom_block_size_scale_and_acc_dtype_to_tokamax(self):
    _skip_if_no_tokamax_native_fp8(self)
    emb, mlp = 1024, 1024
    lhs = jax.ShapeDtypeStruct((256, emb), jnp.bfloat16)
    ste_lhs = quantizations.Fp8SteTokens(
        jax.ShapeDtypeStruct((256, emb), jnp.bfloat16),
        jax.ShapeDtypeStruct((256, emb), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((256, 1), jnp.float32),
    )
    wi = quantizations.Fp8SteWeight(
        jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((4, 1, 2 * mlp), jnp.float32),
        native=True,
        lhs_quant_block_size=512,
        lhs_f32_scale=False,
        acc_dtype=jnp.dtype(jnp.bfloat16),
    )
    wo = quantizations.Fp8SteWeight(
        jax.ShapeDtypeStruct((4, mlp, emb), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, mlp, emb), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((4, 1, emb), jnp.float32),
        native=True,
        lhs_quant_block_size=512,
        lhs_f32_scale=False,
        acc_dtype=jnp.dtype(jnp.bfloat16),
    )
    gs = jax.ShapeDtypeStruct((4,), jnp.int32)
    wi_tiling = (128, 512, 2 * mlp, 128, 256, 256, 128, 256, 256)
    wo_tiling = (128, 512, 256, 128, 256, mlp, 128, 256, 256)

    def run_ops(x, x_ste, w1, w2, g):
      act, gate, up = megablox_ops.gmm_silu(x, w1, g, tiling=wi_tiling, return_pre_act=True)
      out = megablox_ops.gmm_dswiglu(act, w2, gate, up, g, tiling=wo_tiling)
      ste_act = megablox_ops.gmm_silu(x_ste, w1, g, tiling=wi_tiling, return_pre_act=False)
      return out, ste_act

    recorded = self._trace_native_ops_kwargs(run_ops, lhs, ste_lhs, wi, wo, gs)
    self.assertLen(recorded, 3)
    for name, kw in recorded[:2]:
      with self.subTest(callee=name):
        ukw = kw if name == "gmm_v2_fusible" else kw["upstream_kwargs"]
        self.assertTrue(kw["maybe_quantize_lhs"])
        self.assertEqual(ukw["lhs_quant_block_size"], 512)
        self.assertFalse(ukw["lhs_f32_scale"])
        self.assertEqual(ukw["acc_dtype"], jnp.bfloat16)
    ste_name, ste_kw = recorded[2]
    self.assertEqual(ste_name, "gmm_v2_fusible")
    self.assertFalse(ste_kw["maybe_quantize_lhs"])
    self.assertEqual(ste_kw["acc_dtype"], jnp.bfloat16)

  def test_native_ops_reject_misaligned_multi_k_tile_k_for_block_size(self):
    _skip_if_no_tokamax_native_fp8(self)
    emb, mlp = 1536, 512
    lhs = jax.ShapeDtypeStruct((256, emb), jnp.bfloat16)
    ste_lhs = quantizations.Fp8SteTokens(
        jax.ShapeDtypeStruct((256, emb), jnp.bfloat16),
        jax.ShapeDtypeStruct((256, emb), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((256, 1), jnp.float32),
    )
    wi = quantizations.Fp8SteWeight(
        jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, emb, 2 * mlp), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((4, 1, 2 * mlp), jnp.float32),
        native=True,
        lhs_quant_block_size=512,
    )
    gs = jax.ShapeDtypeStruct((4,), jnp.int32)
    misaligned_tiling = (128, 768, 2 * mlp, 128, 256, 256, 128, 256, 256)
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(single_mesh):
      with self.assertRaisesRegex(ValueError, "divisible by lhs_quant_block_size"):
        jax.jit(lambda x, w, g: megablox_ops.gmm_silu(x, w, g, tiling=misaligned_tiling)).trace(lhs, wi, gs)
      with self.assertRaisesRegex(ValueError, "divisible by lhs_quant_block_size"):
        jax.jit(
            lambda x, w, g: megablox_ops.gmm(x, w, g, tiling=misaligned_tiling, use_tokamax_backend=True, use_gmm_v2=True)
        ).trace(lhs, wi, gs)
      # Pre-quantized Fp8SteTokens does not quantize along K in-kernel and stays unconstrained by lhs_quant_block_size.
      jax.jit(lambda x, w, g: megablox_ops.gmm_silu(x, w, g, tiling=misaligned_tiling)).trace(ste_lhs, wi, gs)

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
    mlir = self._lower_routed_moe_tpu7x_mlir(cfg, intermediate_dim=_MOE_MLP)
    self.assertIn("lhs_f32_scale", mlir)
    self.assertIn("rhs_contract_dequant", mlir)

  def test_tpu7x_routed_moe_lowering_for_block_wise_multi_k_without_fp8_dispatch(self):
    _skip_if_no_tokamax_native_fp8(self)
    # Use block_size=256 (non-default; backward DLHS omits lhs_quant_block_size and emits 512)
    # with tile_k=512 so the MLIR assertion checks forward block-wise wiring non-vacuously.
    cfg = _pycfg(
        **{
            **_NATIVE,
            "base_emb_dim": 1024,
            "base_mlp_dim": 1024,
            "base_moe_mlp_dim": 1024,
            "wi_tile_fwd_embed_dim": 512,
            "wi_tile_fwd_mlp_dim": 2048,
            "wo_tile_fwd_mlp_dim": 512,
            "wo_tile_dlhs_mlp_dim": 1024,
            "moe_fp8_fake_quant_hoist": "gather8_vmem",
            "moe_fp8_native_fwd_lhs_block_size": 256,
            "moe_fp8_native_fwd_lhs_f32_scale": False,
            "moe_fp8_native_fwd_acc_dtype": "bfloat16",
            "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
            "moe_gmm_v2_dlhs_transpose_rhs": True,
            "use_ring_of_experts": True,
            "use_ragged_sort": True,
            "ici_fsdp_parallelism": 2,
            "ici_expert_parallelism": 2,
            "custom_mesh_and_rule": "cp-as-ep",
            "per_device_batch_size": 1,
        }
    )
    mlir = self._lower_routed_moe_tpu7x_mlir(cfg, intermediate_dim=1024)
    self.assertNotIn("lhs_f32_scale", mlir)
    self.assertIn("rhs_contract_dequant", mlir)
    self.assertIn("tk_512", mlir)
    self.assertIn(r"\22acc_dtype\22:\22bfloat16\22", mlir)
    self.assertIn(r"\22lhs_cfgs.quant_block_size\22:256", mlir)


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
    # 16-aligned, non-tile_m-divisible rows with uneven + empty groups and an all-zero activation row.
    gs_list = (37, 0, 107, 64)
    m_rows = sum(gs_list)
    x_np = (rng.standard_normal((m_rows, emb)) * 0.2).astype(np.float32)
    x_np[10] = 0.0
    x = jnp.asarray(x_np, jnp.bfloat16)
    dout = jnp.asarray(rng.standard_normal((m_rows, emb)) * 0.5, jnp.bfloat16)
    gs = jnp.array(gs_list, jnp.int32)
    wi_tiling = (128, emb, 2 * mlp, 128, 256, 256, 128, 256, 256)
    wo_tiling = (128, mlp, 256, 128, 256, mlp, 128, 256, 256)
    starts = tuple(int(v) for v in np.cumsum((0, *gs_list[:-1])))

    def _bits(arr):
      a = np.asarray(jax.device_get(arr))
      return a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])

    def ref_q_row_ste(a):
      qmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
      a_f32 = a.astype(jnp.float32)
      absmax = jnp.max(jnp.abs(a_f32), axis=-1, keepdims=True)
      s = jnp.maximum(absmax, 1e-12) / qmax
      q_f32 = (a_f32 / s).astype(jnp.float8_e4m3fn).astype(jnp.float32) * s
      return jax.lax.stop_gradient(q_f32) + (a_f32 - jax.lax.stop_gradient(a_f32))

    def ref_grouped_mm(a_f32, w_f32):
      parts = [jnp.matmul(a_f32[s : s + n], w_f32[i]) for i, (s, n) in enumerate(zip(starts, gs_list)) if n > 0]
      return jnp.concatenate(parts, axis=0)

    def ref_wi(x_in, wi_w):
      with jax.default_matmul_precision("highest"):
        wi_q = c_wi.astype(jnp.float32) * s_wi
        wi_f32 = wi_w.astype(jnp.float32)
        wi_ste = jax.lax.stop_gradient(wi_q) + (wi_f32 - jax.lax.stop_gradient(wi_f32))
        h = ref_grouped_mm(ref_q_row_ste(x_in), wi_ste)
        g, u = jnp.split(h, 2, axis=-1)
        act = g * jax.nn.sigmoid(g) * u
        return g, u, act

    def ref_wo(act_in, wo_w):
      with jax.default_matmul_precision("highest"):
        wo_q = c_wo.astype(jnp.float32) * s_wo
        wo_f32 = wo_w.astype(jnp.float32)
        wo_ste = jax.lax.stop_gradient(wo_q) + (wo_f32 - jax.lax.stop_gradient(wo_f32))
        return ref_grouped_mm(ref_q_row_ste(act_in), wo_ste)

    def ref_loss(x_in, wi_w, wo_w):
      g, u, act = ref_wi(x_in, wi_w)
      out = ref_wo(act, wo_w)
      return jnp.sum(out * dout.astype(jnp.float32)), (
          out.astype(jnp.bfloat16),
          act.astype(jnp.bfloat16),
          g.astype(jnp.bfloat16),
          u.astype(jnp.bfloat16),
      )

    def run_native(vmem_dlhs, transpose_wo_drhs=False):
      def loss(x_in, wi_w, wo_w, wo_t_anchor):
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
            act,
            wo_use,
            gate,
            up,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=wo_tiling,
            use_dlhs_transpose_rhs=True,
            rhs_transposed_anchor=wo_t_anchor if transpose_wo_drhs else None,
        )
        return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32)), (out, act, gate, up)

      anchor = jnp.zeros((experts, emb, mlp), jnp.bfloat16)
      return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True))(x, w_wi, w_wo, anchor)

    (_, (o_xla, _, _, _)), (dx_xla, dwi_xla, dwo_xla, _) = run_native(False)
    (_, (o_vmem, act_vmem, gate_vmem, up_vmem)), (dx_vmem, dwi_vmem, dwo_vmem, _) = run_native(True)
    # XLA-dequant vs VMEM-dequant DLHS share the same forward and are bit-identical in backward.
    for a, b in ((o_vmem, o_xla), (dx_vmem, dx_xla), (dwi_vmem, dwi_xla), (dwo_vmem, dwo_xla)):
      np.testing.assert_array_equal(_bits(a), _bits(b))
    for arr in (o_vmem, act_vmem, gate_vmem, up_vmem, dx_vmem, dwi_vmem, dwo_vmem):
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(arr, np.float32)))))
    # Transposed wo DRHS matches untransposed dwo bit-for-bit after transpose.
    (_, (o_tr, _, _, _)), (dx_tr, dwi_tr, _, dwo_t) = run_native(True, transpose_wo_drhs=True)
    for a, b in ((o_tr, o_vmem), (dx_tr, dx_vmem), (dwi_tr, dwi_vmem), (jnp.swapaxes(dwo_t, 1, 2), dwo_vmem)):
      np.testing.assert_array_equal(_bits(a), _bits(b))

    # Full-mode row_scale backward parity (VMEM DLHS vs XLA DLHS).
    row_scale = jnp.asarray(rng.uniform(0.1, 1.0, size=(m_rows,)), jnp.float32)

    def run_dswiglu_bwd_rs(vmem_dlhs):
      return jax.jit(
          lambda w_in: megablox_ops.gmm_dswiglu_bwd(
              dout,
              act_vmem,
              gate_vmem,
              up_vmem,
              quantizations.dequantize_weight_codes_ste(w_in, c_wo, s_wo, native=True, vmem_dlhs=vmem_dlhs),
              gs,
              preferred_element_type=jnp.bfloat16,
              tiling=wo_tiling,
              row_scale=row_scale,
              use_dlhs_transpose_rhs=True,
          )
      )(w_wo)

    dg0, du0, dd0, dw0 = run_dswiglu_bwd_rs(False)
    dg1, du1, dd1, dw1 = run_dswiglu_bwd_rs(True)
    for a, b in ((dg1, dg0), (du1, du0), (dd1, dd0), (dw1.ste, dw0.ste)):
      np.testing.assert_array_equal(_bits(a), _bits(b))

    (_, (o_full_ref, act_ref, g_ref, u_ref)), (dx_ref, dwi_ref, dwo_ref) = jax.jit(
        jax.value_and_grad(ref_loss, argnums=(0, 1, 2), has_aux=True)
    )(x, w_wi, w_wo)
    ref_wo_jit = jax.jit(lambda a: ref_wo(a, w_wo).astype(jnp.bfloat16))
    o_wo_fed = ref_wo_jit(act_vmem)

    def _rel_l2(got, want):
      g_f, w_f = np.asarray(got, np.float32), np.asarray(want, np.float32)
      return float(np.linalg.norm(g_f - w_f) / np.linalg.norm(w_f))

    diffs = {
        "gate": _rel_l2(gate_vmem, g_ref),
        "up": _rel_l2(up_vmem, u_ref),
        "act": _rel_l2(act_vmem, act_ref),
        "wo_fed": _rel_l2(o_vmem, o_wo_fed),
        "full": _rel_l2(o_vmem, o_full_ref),
        "dx": _rel_l2(dx_vmem, dx_ref),
        "dwi": _rel_l2(dwi_vmem, dwi_ref),
        "dwo": _rel_l2(dwo_vmem, dwo_ref),
    }
    limits = {
        "gate": 5e-3,
        "up": 5e-3,
        "act": 1e-2,
        "wo_fed": 5e-3,
        "full": 3e-2,
        "dx": 2e-2,
        "dwi": 5e-2,
        "dwo": 5e-2,
    }
    for stage, limit in limits.items():
      self.assertLess(diffs[stage], limit, f"stage={stage} exceeded {limit}: {diffs}")

  def test_tpu7x_block_wise_bf16_scale_multi_k_parity(self):
    if jax.devices()[0].platform != "tpu":
      self.skipTest("Requires TPU devices.")
    _skip_if_no_tokamax_native_fp8(self)
    rng = np.random.default_rng(17)
    emb, mlp, experts, block_size = 1024, 1024, 4, 512
    w_wi = jnp.asarray(rng.standard_normal((experts, emb, 2 * mlp)) * 0.02, jnp.bfloat16)
    w_wo = jnp.asarray(rng.standard_normal((experts, mlp, emb)) * 0.02, jnp.bfloat16)
    c_wi, s_wi = quantizations.quantize_weight_codes_per_channel(w_wi)
    c_wo, s_wo = quantizations.quantize_weight_codes_per_channel(w_wo)
    # Uneven, sublane- and tile_m-straddling groups with an empty group and an all-zero activation row.
    gs_list = (37, 0, 107, 64)
    m_rows = sum(gs_list)
    x_np = (rng.standard_normal((m_rows, emb)) * 0.2).astype(np.float32)
    x_np[7] = 0.0
    x = jnp.asarray(x_np, jnp.bfloat16)
    dout = jnp.asarray(rng.standard_normal((m_rows, emb)) * 0.5, jnp.bfloat16)
    gs = jnp.array(gs_list, jnp.int32)
    starts = tuple(int(v) for v in np.cumsum((0, *gs_list[:-1])))

    def _run_block_ref(acc_dtype):
      def ref_q_block_bf16_ste(a):
        qmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
        a_bf16 = a.astype(jnp.bfloat16).reshape(a.shape[0], a.shape[1] // block_size, block_size)
        s = jnp.max(jnp.abs(a_bf16), axis=-1, keepdims=True) / qmax
        s_inv = jnp.where(s == 0, 0, 1 / s)
        q_blk = (a_bf16 * s_inv).astype(jnp.float8_e4m3fn)
        return q_blk, s

      def ref_block_grouped_mm(a_in, w_codes, w_scale, w_master):
        q_blk, a_scale = ref_q_block_bf16_ste(a_in)
        w_f32 = w_master.astype(jnp.float32)
        w_q = w_codes.astype(jnp.float32) * w_scale
        w_ste = jax.lax.stop_gradient(w_q) + (w_f32 - jax.lax.stop_gradient(w_f32))
        n_blocks = a_in.shape[1] // block_size
        parts = []
        for i, (st, n) in enumerate(zip(starts, gs_list)):
          if n == 0:
            continue
          acc = jnp.zeros((n, w_master.shape[2]), dtype=jnp.float32)
          for b in range(n_blocks):
            c0, c1 = b * block_size, (b + 1) * block_size
            a_b_q = q_blk[st : st + n, b, :].astype(jnp.float32)
            a_b_raw = a_in[st : st + n, c0:c1].astype(jnp.float32)
            a_b_s = a_scale[st : st + n, b, :].astype(jnp.float32)
            a_b_ste = jax.lax.stop_gradient(a_b_q * a_b_s) + (a_b_raw - jax.lax.stop_gradient(a_b_raw))
            blk_mm = jnp.matmul(a_b_ste, w_ste[i, c0:c1, :])
            # Match gmm_v2 forward per-block accumulation dtype while keeping STE backward in f32.
            blk_q = blk_mm.astype(acc_dtype).astype(jnp.float32)
            acc = acc + jax.lax.stop_gradient(blk_q) + (blk_mm - jax.lax.stop_gradient(blk_mm))
            acc_q = acc.astype(acc_dtype).astype(jnp.float32)
            acc = jax.lax.stop_gradient(acc_q) + (acc - jax.lax.stop_gradient(acc))
          parts.append(acc)
        return jnp.concatenate(parts, axis=0)

      def ref_loss(x_in, wi_w, wo_w):
        with jax.default_matmul_precision("highest"):
          h = ref_block_grouped_mm(x_in, c_wi, s_wi, wi_w)
          g, u = jnp.split(h, 2, axis=-1)
          act = g * jax.nn.sigmoid(g) * u
          out = ref_block_grouped_mm(act, c_wo, s_wo, wo_w)
        return jnp.sum(out * dout.astype(jnp.float32)), out.astype(jnp.bfloat16)

      return jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2), has_aux=True))(x, w_wi, w_wo)

    def _run_native(wi_tile_k, wo_tile_k, acc_dtype):
      cur_wi_tiling = (128, wi_tile_k, 2 * mlp, 128, 256, 256, 128, 256, 256)
      cur_wo_tiling = (128, wo_tile_k, 256, 128, 256, mlp, 128, 256, 256)

      def native_loss(x_in, wi_w, wo_w):
        wi_use = quantizations.dequantize_weight_codes_ste(
            wi_w,
            c_wi,
            s_wi,
            native=True,
            vmem_dlhs=True,
            lhs_quant_block_size=block_size,
            lhs_f32_scale=False,
            acc_dtype=acc_dtype,
        )
        wo_use = quantizations.dequantize_weight_codes_ste(
            wo_w,
            c_wo,
            s_wo,
            native=True,
            vmem_dlhs=True,
            lhs_quant_block_size=block_size,
            lhs_f32_scale=False,
            acc_dtype=acc_dtype,
        )
        act, gate, up = megablox_ops.gmm_silu(
            x_in,
            wi_use,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=cur_wi_tiling,
            return_pre_act=True,
            use_dlhs_transpose_rhs=True,
        )
        out = megablox_ops.gmm_dswiglu(
            act,
            wo_use,
            gate,
            up,
            gs,
            preferred_element_type=jnp.bfloat16,
            tiling=cur_wo_tiling,
            use_dlhs_transpose_rhs=True,
        )
        return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32)), out

      return jax.jit(jax.value_and_grad(native_loss, argnums=(0, 1, 2), has_aux=True))(x, w_wi, w_wo)

    def _rel_l2(got, want):
      g_f, w_f = np.asarray(got, np.float32), np.asarray(want, np.float32)
      return float(np.linalg.norm(g_f - w_f) / np.linalg.norm(w_f))

    # Multi-K (tile_k=512 on both wi and wo) must match single-K (tile_k=emb/mlp) tightly under 512-col blocks.
    f32_mk = _run_native(512, 512, jnp.float32)
    (_, out_f32_mk), (dx_f32_mk, dwi_f32_mk, dwo_f32_mk) = f32_mk
    (_, out_f32_sk), (dx_f32_sk, dwi_f32_sk, dwo_f32_sk) = _run_native(emb, mlp, jnp.float32)
    for name, a, b in (
        ("out", out_f32_mk, out_f32_sk),
        ("dx", dx_f32_mk, dx_f32_sk),
        ("dwi", dwi_f32_mk, dwi_f32_sk),
        ("dwo", dwo_f32_mk, dwo_f32_sk),
    ):
      self.assertLess(_rel_l2(a, b), 1e-3, f"multi-K vs single-K drift on {name}")

    # Verify both float32 and bfloat16 accumulation against matching block-wise BF16-scale references.
    for acc_dtype in (jnp.float32, jnp.bfloat16):
      with self.subTest(acc_dtype=str(acc_dtype)):
        (_, out_got), (dx_got, dwi_got, dwo_got) = (
            f32_mk if acc_dtype == jnp.float32 else _run_native(512, 512, acc_dtype)
        )
        (_, out_ref), (dx_ref, dwi_ref, dwo_ref) = _run_block_ref(acc_dtype)
        for arr in (out_got, dx_got, dwi_got, dwo_got):
          self.assertTrue(bool(np.all(np.isfinite(np.asarray(arr, np.float32)))))
        self.assertLess(_rel_l2(out_got, out_ref), 3e-2)
        self.assertLess(_rel_l2(dx_got, dx_ref), 2e-2)
        self.assertLess(_rel_l2(dwi_got, dwi_ref), 5e-2)
        self.assertLess(_rel_l2(dwo_got, dwo_ref), 5e-2)


if __name__ == "__main__":
  absltest.main()
