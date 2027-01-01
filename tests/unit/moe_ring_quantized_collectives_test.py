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
"""CPU and TPU tests for ring-of-experts FP8 quantized dispatch/combine and deferred Fp8SteTokens."""

import os
import re
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops as megablox_ops
from maxtext.kernels.ragged import ragged_gather
from maxtext.kernels.ragged import ragged_sort
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
from maxtext.m3.configs import moe_config
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_post_train_test_config_path
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
import yaml

_EMB = 256
_MOE_MLP = 256
_SEQ = 32
_EXPERTS = 8
_TOP_K = 2
_E4M3 = jnp.float8_e4m3fn
_E5M2 = jnp.float8_e5m2
_EP_AXES = ("context", "expert")

_E4M3_MEDIAN_BAND = (0.015, 0.035)
_E4M3_MAX = 0.06
_E5M2_MEDIAN_BAND = (0.03, 0.07)
_LAYER_MEDIAN_BAND = (0.010, 0.045)
_LAYER_MAX = 0.12
_GRAD_REL_MAX = 0.12
_BROKEN_MIN = 0.5

_BASE_MODEL = {
    "model_name": "qwen3.5-397b-a17b",
    "override_model_config": True,
    "base_num_decoder_layers": 4,
    "base_emb_dim": _EMB,
    "base_mlp_dim": _MOE_MLP,
    "base_moe_mlp_dim": _MOE_MLP,
    "num_experts": _EXPERTS,
    "num_experts_per_tok": _TOP_K,
    "max_target_length": _SEQ,
    "max_prefill_predict_length": _SEQ,
    "per_device_batch_size": 1,
    "dtype": "bfloat16",
    "weight_dtype": "float32",
    "float32_gate_logits": True,
    "megablox": False,
    "sparse_matmul": True,
    "use_tokamax_gmm": False,
    "use_gmm_v2": False,
    "use_ring_of_experts": True,
    "use_ragged_sort": True,
    "use_custom_sort_vjp": False,
    "ragged_buffer_factor": 2.0,
    "num_moe_token_chunks": 2,
    "custom_mesh_and_rule": "cp-as-ep",
    "ici_fsdp_parallelism": 1,
    "ici_context_parallelism": 2,
    "ici_expert_parallelism": 2,
    "context_parallel_load_balance": False,
    "ring_of_experts_row_major_reduce_scatter": True,
    "use_random_routing": True,
    "moe_ring_pipeline_mode": "software_pipeline",
}


def _row_rel(ref, new):
  """Per-row relative L2 error (last axis is the row)."""
  ref = np.asarray(ref, np.float64).reshape(-1, np.shape(ref)[-1])
  new = np.asarray(new, np.float64).reshape(-1, np.shape(new)[-1])
  norm = np.linalg.norm(ref, axis=-1)
  keep = norm > 0
  return np.linalg.norm(new - ref, axis=-1)[keep] / norm[keep]


def _stats(r):
  return float(np.median(r)), float(np.quantile(r, 0.99)), float(np.max(r))


def _in_band(v, band):
  return band[0] <= v <= band[1]


def _spread_rows(key, shape, dtype=jnp.bfloat16):
  """Generates rows with log-normal magnitude spread across 3 decades so dropped/wrong scales fail loudly."""
  k1, k2 = jax.random.split(key, 2)
  row_scale = jnp.exp(2.0 * jax.random.normal(k2, (*shape[:-1], 1)))
  return (jax.random.normal(k1, shape, jnp.float32) * row_scale).astype(dtype)


def _pycfg(rl: bool = False, **overrides):
  """Initializes pretrain or RL pyconfig without touching global cluster state."""
  if rl:
    argv = [
        os.path.join(MAXTEXT_PKG_DIR, "trainers", "post_train", "rl", "train_rl.py"),
        get_post_train_test_config_path(),
    ]
  else:
    argv = [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()]
  kwargs = {
      "run_name": "moe_ring_quantized_collectives",
      "enable_checkpointing": False,
      "log_config": False,
      "skip_jax_distributed_system": True,
      **_BASE_MODEL,
      "ici_context_parallelism": max(1, jax.device_count() // 2),
      "ici_expert_parallelism": 2 if jax.device_count() >= 2 else 1,
      **overrides,
  }
  return pyconfig.initialize(argv, **kwargs)


def _valid_cfg_kwargs(**overrides):
  """Minimal standalone MaxTextConfig/RLConfig kwargs for validator tests."""
  base = {
      "run_name": "ring_q_cfg",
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
      "te_moe_block": False,
      "use_ring_of_experts": True,
      "use_ragged_sort": True,
      "ragged_buffer_factor": 2.0,
      "ici_expert_parallelism": 2,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
  }
  base.update(overrides)
  return base


def _ep_mesh():
  n = jax.device_count()
  return jax.make_mesh((max(1, n // 2), 2 if n >= 2 else 1), _EP_AXES)


def _build_layer(cfg, mesh):
  return moe.RoutedMoE(
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.moe_mlp_dim,
      weight_dtype=cfg.weight_dtype,
      dtype=cfg.dtype,
      rngs=nnx.Rngs(params=0),
  )


class ConfigValidationTest(parameterized.TestCase):
  """Tests MaxTextConfig, RLConfig, batch-split rejection, deferred multi-K wi, and M3 parity."""

  def test_no_new_flags_and_defaults_empty(self):
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base = yaml.safe_load(f)
    for removed in (
        "moe_fp8_bwd_dispatch",
        "moe_fp8_bwd_dispatch_qtype",
        "moe_fp8_combine",
        "moe_fp8_combine_pin_sparse_core",
        "moe_fp8_token_all_gather",
    ):
      self.assertNotIn(removed, config_types.MoEGeneral.model_fields)
      self.assertNotIn(removed, base)
    for reused in ("moe_quantize_dispatch_fwd_method", "moe_quantize_combine_fwd_method"):
      self.assertEqual(base[reused], "")
      self.assertEqual(getattr(_pycfg(), reused), "")
    self.assertIn("moe_fp8_native_fwd", moe_config._UNSUPPORTED_BOOL_OFF_MOE_FIELDS)  # pylint: disable=protected-access
    self.assertIn(
        "moe_quantize_dispatch_fwd_method",
        moe_config._UNSUPPORTED_OPTIONAL_STR_MOE_FIELDS,  # pylint: disable=protected-access
    )
    self.assertIn(
        "moe_quantize_combine_fwd_method",
        moe_config._UNSUPPORTED_OPTIONAL_STR_MOE_FIELDS,  # pylint: disable=protected-access
    )

  @parameterized.parameters(
      ("moe_quantize_dispatch_fwd_method", "rowwise"),
      ("moe_quantize_dispatch_fwd_method", "rowwise@e4m3"),
      ("moe_quantize_combine_fwd_method", "rowwise"),
      ("moe_quantize_combine_fwd_method", "rowwise@e4m3"),
  )
  def test_ring_accepts_rowwise_e4m3_on_maxtext_and_rl_config(self, knob, method):
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      cfg = cls(**_valid_cfg_kwargs(**{knob: method}))
      self.assertEqual(getattr(cfg, knob), method)
    cfg_py = _pycfg(rl=True, **{knob: method})
    self.assertEqual(getattr(cfg_py, knob), method)

  @parameterized.parameters(
      ("moe_quantize_dispatch_fwd_method", "fixed,1.0", "only supports 'rowwise' or 'rowwise@e4m3'"),
      ("moe_quantize_dispatch_fwd_method", "rowwise@e5m2", "only supports 'rowwise' or 'rowwise@e4m3'"),
      ("moe_quantize_combine_fwd_method", "fixed,4.0", "only supports 'rowwise' or 'rowwise@e4m3'"),
      ("moe_quantize_combine_fwd_method", "rowwise@e5m2", "only supports 'rowwise' or 'rowwise@e4m3'"),
      ("moe_quantize_dispatch_fwd_method", "foo", "Unsupported moe_quantize_dispatch_fwd_method='foo'"),
      ("moe_quantize_dispatch_bwd_method", "rowwise", "requires use_ring_of_experts=False"),
  )
  def test_ring_rejects_unsupported_methods(self, knob, method, pattern):
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      with self.assertRaisesRegex(ValueError, re.escape(pattern)):
        cls(**_valid_cfg_kwargs(**{knob: method}))

  def test_ring_rejects_batch_split_and_incompatible_prereqs(self):
    fused_gmm3d_ep = {
        "moe_use_fused_gmm3d": True,
        "prefuse_moe_weights": False,
        "moe_unsliced_prefused_wi": False,
        "moe_flat_fsdp_weights": True,
        "capacity_factor": -1.0,
        "moe_tc_ragged_sort": True,
        "moe_tc_window_routing": True,
        "moe_fused_gmm3d_gmm_combine": True,
        "moe_dropless_fallback": None,
        "ragged_buffer_factor": 1.5,
        "eval_interval": 0,
    }
    cases = (
        ("moe_quantize_dispatch_fwd_method", {"enable_batch_split": True}, "enable_batch_split=False"),
        ("moe_quantize_combine_fwd_method", {"enable_batch_split": True}, "enable_batch_split=False"),
        ("moe_quantize_dispatch_fwd_method", {"use_batch_split_schedule": True}, "use_batch_split_schedule=False"),
        ("moe_quantize_combine_fwd_method", {"use_batch_split_schedule": True}, "use_batch_split_schedule=False"),
        ("moe_quantize_dispatch_fwd_method", {"sparse_matmul": False}, "sparse_matmul=True"),
        (
            "moe_quantize_dispatch_fwd_method",
            {"te_moe_block": True, "te_gmm_quantization": "te_no_quant"},
            "te_moe_block=False",
        ),
        (
            "moe_quantize_dispatch_fwd_method",
            {"moe_quantize_token_all_gather": True, "quantization": "fp8_full", "use_qwix_quantization": True},
            "moe_quantize_token_all_gather=False",
        ),
        (
            "moe_quantize_dispatch_fwd_method",
            {
                "moe_tc_ragged_3d_dispatch": True,
                "moe_tc_ragged_sort": True,
                "moe_tc_ragged_3d_gmm": True,
                "moe_gmm_fusion_mode": "none",
            },
            "moe_tc_ragged_3d_dispatch=False",
        ),
        ("moe_quantize_dispatch_fwd_method", {"num_moe_emb_chunks": 2}, "num_moe_emb_chunks=0"),
        (
            "moe_quantize_dispatch_fwd_method",
            {"moe_pin_sparse_core_all_gathers": True},
            "moe_pin_sparse_core_all_gathers=False",
        ),
        (
            "moe_quantize_dispatch_fwd_method",
            {"moe_pin_sparse_core_ep_all_gathers": True},
            "moe_pin_sparse_core_ep_all_gathers=False",
        ),
        (
            "moe_quantize_combine_fwd_method",
            {"moe_combine_bwd_direct_qarray": True},
            "moe_combine_bwd_direct_qarray=False",
        ),
        ("moe_quantize_dispatch_fwd_method", fused_gmm3d_ep, "moe_use_fused_gmm3d=False"),
        ("moe_quantize_combine_fwd_method", fused_gmm3d_ep, "moe_use_fused_gmm3d=False"),
    )
    for knob, extra, req in cases:
      with self.subTest(knob=knob, extra=extra):
        for cls in (config_types.MaxTextConfig, config_types.RLConfig):
          if extra.get("use_batch_split_schedule") and cls is config_types.RLConfig:
            continue
          with self.assertRaisesRegex(ValueError, re.escape(req)):
            cls(**_valid_cfg_kwargs(**{knob: "rowwise", **extra}))

  def test_deferred_fp8_token_dispatch_allows_multi_k_tile_wi_only(self):
    deferred = {
        "fp8_moe_fake_quant": True,
        "moe_fp8_fake_quant_hoist": "gather8_vmem",
        "moe_fp8_native_fwd": True,
        "moe_quantize_dispatch_fwd_method": "rowwise@e4m3",
        "moe_gmm_fusion_mode": "swiglu_fwd_bwd",
        "wi_tile_fwd_embed_dim": _EMB // 2,
        "wi_tile_fwd_mlp_dim": 2 * _MOE_MLP,
        "wo_tile_fwd_mlp_dim": _MOE_MLP,
        "wo_tile_dlhs_mlp_dim": _MOE_MLP,
    }
    for cls in (config_types.MaxTextConfig, config_types.RLConfig):
      cfg = cls(**_valid_cfg_kwargs(**deferred))
      self.assertTrue(config_types.uses_deferred_fp8_token_dispatch(cfg))
      self.assertEqual(cfg.wi_tile_fwd_embed_dim, _EMB // 2)
      with self.assertRaisesRegex(ValueError, re.escape("wi_tile_fwd_embed_dim dividing")):
        cls(**_valid_cfg_kwargs(**{**deferred, "wi_tile_fwd_embed_dim": 192}))
      with self.assertRaisesRegex(ValueError, re.escape(f"wo_tile_fwd_mlp_dim={_MOE_MLP}")):
        cls(**_valid_cfg_kwargs(**{**deferred, "wo_tile_fwd_mlp_dim": _MOE_MLP // 2}))

    eval_cfg = config_types.MaxTextConfig(
        **_valid_cfg_kwargs(
            **{
                **deferred,
                "custom_mesh_and_rule_for_eval": "tp-as-ep",
                "eval_wi_tile_fwd_embed_dim": _EMB // 2,
                "eval_wo_tile_fwd_mlp_dim": _MOE_MLP,
            }
        )
    )
    self.assertEqual(eval_cfg.eval_wi_tile_fwd_embed_dim, _EMB // 2)
    with self.assertRaisesRegex(ValueError, re.escape("eval_wi_tile_fwd_embed_dim dividing")):
      config_types.MaxTextConfig(
          **_valid_cfg_kwargs(
              **{
                  **deferred,
                  "custom_mesh_and_rule_for_eval": "tp-as-ep",
                  "eval_wi_tile_fwd_embed_dim": 192,
                  "eval_wo_tile_fwd_mlp_dim": _MOE_MLP,
              }
          )
      )

  def test_rl_config_fixed_bwd_manual_grad_accum_warns_cleanly(self):
    with mock.patch.object(max_logging, "warning") as warning:
      cfg = config_types.RLConfig(
          **_valid_cfg_kwargs(
              moe_quantize_combine_bwd_method="fixed,1.0",
              gradient_accumulation_steps=2,
              use_tunix_gradient_accumulation=False,
          )
      )
    self.assertEqual(cfg.moe_quantize_combine_bwd_method, "fixed,1.0")
    self.assertTrue(any("xent_sum" in str(c.args[0]) for c in warning.call_args_list))


class RaggedAndHelperUnitTest(parameterized.TestCase):
  """Tests 8-bit ragged_gather/sort, squeezed scales, and ring FP8 helper math & positive controls."""

  def test_ragged_gather_8bit_with_weights_raises_not_implemented(self):
    x = jnp.zeros((32, 128), jnp.float8_e4m3fn)
    idx = jnp.arange(32, dtype=jnp.int32)
    weights = jnp.ones((32,), jnp.float32)
    with self.assertRaisesRegex(NotImplementedError, "8-bit ragged_gather with weights"):
      ragged_gather.ragged_gather(x, idx, jnp.int32(0), jnp.int32(32), weights=weights, has_weights=True)

  @parameterized.product(index_math=("sort", "count"), buffer_size=(None, 20))
  def test_ring_ragged_sort_fp8_ste_tokens_matches_dequant_and_zeroes_nans(self, index_math, buffer_size):
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((16, 128)) * 0.5
    tokens = jnp.asarray(raw, jnp.bfloat16)
    # NaN-poison unused rows' scales & verify invalid sorted slots are unconditionally zeroed even on valid masks.
    topk_ids = jnp.asarray(rng.integers(0, 4, size=(16, 2), dtype=np.int32))
    upstream = jnp.asarray(rng.standard_normal((buffer_size or 32, 128)) * 0.25, jnp.bfloat16)
    spec = moe._parse_a2a_quant_method("rowwise@e4m3", _E4M3)  # pylint: disable=protected-access
    qcodes, qscale = jax.jit(lambda a: moe._a2a_quantize_rows(a, spec))(tokens)  # pylint: disable=protected-access
    tokens_deq = jax.jit(lambda q, s: moe._a2a_dequantize_rows(q, s, jnp.bfloat16))(  # pylint: disable=protected-access
        qcodes, qscale
    )
    mesh = jax.make_mesh((1,), ("expert",))

    @jax.jit
    def run_ste(x):
      ste = quantizations.Fp8SteTokens(ste=x, codes=qcodes, scale=qscale, dtype=x.dtype)

      def body(tok_in):
        sorted_ste, *_ = ragged_sort.ring_ragged_sort(
            tok_in,
            topk_ids,
            num_experts=4,
            topk=2,
            ep_name="expert",
            ep_size=1,
            buffer_size=buffer_size,
            enforce_gather_fallback=True,
            enforce_gather_reduce_fallback=True,
            index_math=index_math,
        )
        val = sorted_ste.dequantize()
        return jax.lax.stop_gradient(val) + (sorted_ste.ste - jax.lax.stop_gradient(sorted_ste.ste)), sorted_ste.codes

      (out, codes) = jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(quantizations.Fp8SteTokens(P(), P(), P(), dtype=x.dtype),),
          out_specs=(P(), P()),
          check_vma=False,
      )(ste)
      return jnp.sum(out.astype(jnp.float32) * upstream.astype(jnp.float32)), (out, codes)

    @jax.jit
    def run_ref(x):
      def body(tok_in):
        sorted_bf16, *_ = ragged_sort.ring_ragged_sort(
            tok_in,
            topk_ids,
            num_experts=4,
            topk=2,
            ep_name="expert",
            ep_size=1,
            buffer_size=buffer_size,
            enforce_gather_fallback=True,
            enforce_gather_reduce_fallback=True,
            index_math=index_math,
        )
        return sorted_bf16

      out = jax.shard_map(body, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False)(x)
      return jnp.sum(out.astype(jnp.float32) * upstream.astype(jnp.float32)), out

    (_, (out_ste, _)), grad_ste = jax.value_and_grad(run_ste, has_aux=True)(tokens)
    (_, out_ref), grad_ref = jax.value_and_grad(run_ref, has_aux=True)(tokens_deq)
    np.testing.assert_array_equal(np.asarray(out_ste).view(np.uint16), np.asarray(out_ref).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(grad_ste).view(np.uint16), np.asarray(grad_ref).view(np.uint16))

    # Positive control for S-g: NaNs injected into invalid ragged_gather lanes must be zeroed (uncached jit + ep=2).
    n_ep = 2 if jax.device_count() >= 2 else 1
    mesh2 = jax.make_mesh((n_ep,), ("expert",))
    # Route 10 slots to shard 0 (experts 0..1) and 22 to experts 2..3 so both buffer_size modes have real invalid rows.
    sh_ep = NamedSharding(mesh2, P("expert"))
    imb_ids = jax.device_put(jnp.asarray(([[0, 1]] * 5 + [[2, 3]] * 11) * n_ep, dtype=jnp.int32), sh_ep)
    qcodes2 = jax.device_put(jnp.tile(qcodes, (n_ep, 1)), sh_ep)
    qscale2 = jax.device_put(jnp.tile(qscale, (n_ep, 1)), sh_ep)
    tokens2 = jax.device_put(jnp.tile(tokens, (n_ep, 1)), sh_ep)
    orig_rg = ragged_sort.ragged_gather

    def poisoned_rg(data, idx, starts, ends, **kw):
      out = orig_rg(data, idx, starts, ends, **kw)
      r = jnp.arange(out.shape[0], dtype=jnp.int32)
      invalid = (r < starts[0]) | (r >= ends[0])
      return jnp.where(invalid[:, None], jnp.full((), jnp.nan, out.dtype), out)

    with mock.patch.object(ragged_sort, "ragged_gather", side_effect=poisoned_rg) as mock_rg:

      @jax.jit
      def run_poisoned(x, c, s, ids):
        def body(tok_in, r_ids):
          sorted_ste, *_ = ragged_sort.ring_ragged_sort(
              tok_in,
              r_ids,
              num_experts=4,
              topk=2,
              ep_name="expert",
              ep_size=n_ep,
              buffer_size=buffer_size,
              enforce_gather_fallback=True,
              enforce_gather_reduce_fallback=True,
              index_math=index_math,
          )
          return sorted_ste.dequantize(), sorted_ste.codes

        return jax.shard_map(
            body,
            mesh=mesh2,
            in_specs=(quantizations.Fp8SteTokens(P("expert"), P("expert"), P("expert"), dtype=x.dtype), P("expert")),
            out_specs=(P("expert"), P("expert")),
            check_vma=False,
        )(quantizations.Fp8SteTokens(ste=x, codes=c, scale=s, dtype=x.dtype), ids)

      zeroed_out, zeroed_codes = run_poisoned(tokens2, qcodes2, qscale2, imb_ids)
    mock_rg.assert_called()
    self.assertTrue(bool(np.all(np.isfinite(np.asarray(zeroed_out, np.float32)))))
    self.assertFalse(bool(np.any(np.isnan(np.asarray(zeroed_codes, np.float32)))))
    codes_arr = np.asarray(zeroed_codes, np.float32)
    self.assertGreater(int(np.count_nonzero(codes_arr)), 0)
    if n_ep == 2:
      buf_len = buffer_size or 32
      # Shard 0 has 10 valid slots (rows 0..9); trailing slots (10:buf_len) are invalid and must all be zeroed.
      np.testing.assert_array_equal(codes_arr[10:buf_len], 0.0)
      self.assertGreater(int(np.count_nonzero(codes_arr[:10])), 0)

  def test_scales_squeezed_before_collectives_avoid_tpu_128_lane_padding(self):
    """Verifies scale all_gather and all_to_all squeeze trailing singleton dims for 3D and 4D tensors."""
    mesh = _ep_mesh()
    n = jax.device_count()

    def trace_collectives(shape):
      x = jax.ShapeDtypeStruct((n, 16, *shape), jnp.bfloat16, sharding=NamedSharding(mesh, P(_EP_AXES)))

      def fn(z):
        def inner(local):
          ag = moe._ep_quantized_token_all_gather(  # pylint: disable=protected-access
              local,
              _EP_AXES,
              lambda t: jax.lax.all_gather(t, axis_name=_EP_AXES, tiled=True),
              method="rowwise@e4m3",
              defer_dequant=False,
          )
          return moe._moe_combine_psum_scatter(  # pylint: disable=protected-access
              ag, _EP_AXES, scatter_dimension=0, tiled=True, bwd_method="rowwise@e5m2", fwd_method="rowwise@e4m3"
          )

        return jax.shard_map(inner, mesh=mesh, in_specs=(P(_EP_AXES),), out_specs=P(_EP_AXES), check_vma=False)(z)

      return jax.make_jaxpr(jax.value_and_grad(lambda z: jnp.sum(fn(z).astype(jnp.float32))))(x).jaxpr

    def _walk(jp, out):
      for eqn in jp.eqns:
        if eqn.primitive.name in ("all_gather", "all_to_all"):
          av = eqn.invars[0].aval
          if av.dtype == jnp.float32:
            out.append((eqn.primitive.name, tuple(av.shape)))
        for p in eqn.params.values():
          for sub in p if isinstance(p, (list, tuple)) else (p,):
            sub = getattr(sub, "jaxpr", sub)
            if hasattr(sub, "eqns"):
              _walk(sub, out)

    for feat_shape in ((256,), (2, 128)):
      with self.subTest(feat_shape=feat_shape):
        jaxpr = trace_collectives(feat_shape)
        f32_shapes = []
        _walk(jaxpr, f32_shapes)
        # All f32 scale collectives must be squeezed to 2D `(batch, seq)` with minor dim = 16 (never trailing 1!).
        self.assertNotEmpty(f32_shapes)
        for prim, shp in f32_shapes:
          self.assertLen(shp, 2, f"{prim} carried unsqueezed scale shape {shp}")
          self.assertGreater(shp[-1], 1, f"{prim} had size-1 minor dim {shp}")

  def test_single_shard_dispatch_roundtrip(self):
    mesh = jax.make_mesh((1,), ("expert",))
    x = jax.device_put(_spread_rows(jax.random.PRNGKey(0), (1, 16, 128), jnp.bfloat16), NamedSharding(mesh, P("expert")))
    f = jax.jit(
        jax.shard_map(
            lambda z: moe._ep_quantized_token_all_gather(  # pylint: disable=protected-access
                z, "expert", lambda t: jax.lax.all_gather(t, axis_name="expert", tiled=True), method="rowwise"
            ),
            mesh=mesh,
            in_specs=(P("expert"),),
            out_specs=P("expert"),
            check_vma=False,
        )
    )
    got = np.asarray(f(x).astype(jnp.float32))
    spec = moe._parse_a2a_quant_method("rowwise", _E4M3)  # pylint: disable=protected-access

    @jax.jit
    def ref_roundtrip(z):
      q, s = moe._a2a_quantize_rows(z.reshape(-1, 128), spec)  # pylint: disable=protected-access
      return (  # pylint: disable=protected-access
          moe._a2a_dequantize_rows(q, s, jnp.bfloat16).reshape(z.shape).astype(jnp.float32)
      )

    want = np.asarray(ref_roundtrip(x))
    np.testing.assert_array_equal(got, want)

  def test_dispatch_helper_band_zero_rows_and_broken_controls(self):
    mesh = _ep_mesh()
    n, s, e = jax.device_count(), 64, 128
    k1, k2 = jax.random.split(jax.random.PRNGKey(5), 2)
    x = _spread_rows(k1, (n, s, e), jnp.bfloat16).at[:, 3, :].set(0.0)
    w = jax.random.normal(k2, (n, n, s, e), jnp.float32)
    xs = jax.device_put(x, NamedSharding(mesh, P(_EP_AXES)))

    def gather_plain(z):
      return jax.lax.all_gather(z, axis_name=_EP_AXES, tiled=True)

    def run(fn):
      sm = jax.shard_map(
          lambda z: fn(z)[None], mesh=mesh, in_specs=(P(_EP_AXES),), out_specs=P(_EP_AXES), check_vma=False
      )
      return jax.jit(sm)(xs)

    exact = np.broadcast_to(np.asarray(x, np.float32)[None], (n, n, s, e))
    got = np.asarray(
        run(
            lambda z: moe._ep_quantized_token_all_gather(  # pylint: disable=protected-access
                z, _EP_AXES, gather_plain, method="rowwise@e4m3"
            )
        ).astype(jnp.float32)
    )
    med, _, mx = _stats(_row_rel(exact, got))
    self.assertTrue(_in_band(med, _E4M3_MEDIAN_BAND), med)
    self.assertLessEqual(mx, _E4M3_MAX)
    np.testing.assert_array_equal(got[:, :, 3, :], 0.0)

    def _broken_no_scale(z):
      q, _ = moe._a2a_quantize_rows(  # pylint: disable=protected-access
          z.reshape(-1, e), moe.A2aQuantSpec("rowwise", _E4M3)
      )
      return gather_plain(q.reshape(z.shape)).astype(z.dtype)

    def _broken_local_scale(z):
      q, sc = moe._a2a_quantize_rows(  # pylint: disable=protected-access
          z.reshape(-1, e), moe.A2aQuantSpec("rowwise", _E4M3)
      )
      return (
          gather_plain(q.reshape(z.shape)).astype(jnp.float32)
          * jnp.concatenate([sc.reshape(z.shape[:-1])[..., None]] * n, axis=0)
      ).astype(z.dtype)

    for bad_fn in (_broken_no_scale, _broken_local_scale):
      self.assertGreater(_stats(_row_rel(exact, np.asarray(run(bad_fn), np.float32)))[0], _BROKEN_MIN)

    def grad_of(fn):
      return np.asarray(
          jax.jit(
              jax.grad(
                  lambda z: jnp.sum(
                      jax.shard_map(
                          lambda t: fn(t)[None],
                          mesh=mesh,
                          in_specs=(P(_EP_AXES),),
                          out_specs=P(_EP_AXES),
                          check_vma=False,
                      )(z).astype(jnp.float32)
                      * w
                  )
              )
          )(xs).astype(jnp.float32)
      )

    g_plain = grad_of(gather_plain)
    g_fp8 = grad_of(
        lambda z: moe._ep_quantized_token_all_gather(  # pylint: disable=protected-access
            z, _EP_AXES, gather_plain, method="rowwise@e4m3"
        )
    )
    np.testing.assert_array_equal(g_fp8, g_plain)
    g_fp8_deferred = grad_of(
        lambda z: moe._ep_quantized_token_all_gather(  # pylint: disable=protected-access
            z, _EP_AXES, gather_plain, method="rowwise@e4m3", defer_dequant=True
        ).ste
    )
    np.testing.assert_array_equal(g_fp8_deferred, g_plain)

  @parameterized.parameters(((256,),), ((2, 128),))
  def test_combine_helper_3d_and_4d_band_and_broken_controls(self, feat_shape):
    mesh = _ep_mesh()
    n, b, s = jax.device_count(), 2, 32
    k1, k2 = jax.random.split(jax.random.PRNGKey(3), 2)
    x = _spread_rows(k1, (n, n * b, s, *feat_shape), jnp.bfloat16)
    w = jax.random.normal(k2, (n * b, s, *feat_shape), jnp.float32)
    flat = jax.device_put(x.reshape(n * n * b, s, *feat_shape), NamedSharding(mesh, P(_EP_AXES)))
    exact = np.asarray(
        jnp.sum(x.astype(jnp.float32).reshape(n, n, b, s, *feat_shape), axis=0).reshape(n * b, s, *feat_shape)
    )

    def run_fwd(**kw):
      sm = jax.shard_map(
          lambda z: moe._moe_combine_psum_scatter(  # pylint: disable=protected-access
              z, _EP_AXES, scatter_dimension=0, tiled=True, **kw
          ),
          mesh=mesh,
          in_specs=(P(_EP_AXES),),
          out_specs=P(_EP_AXES),
          check_vma=False,
      )
      return np.asarray(jax.jit(sm)(flat).astype(jnp.float32))

    fp8_fwd = run_fwd(fwd_method="rowwise@e4m3")
    med, _, mx = _stats(_row_rel(exact, fp8_fwd))
    self.assertTrue(_in_band(med, _E4M3_MEDIAN_BAND), med)
    self.assertLessEqual(mx, _E4M3_MAX)

    def run_grad(**kw):
      return np.asarray(
          jax.jit(
              jax.grad(
                  lambda z: jnp.sum(
                      jax.shard_map(
                          lambda t: moe._moe_combine_psum_scatter(  # pylint: disable=protected-access
                              t, _EP_AXES, scatter_dimension=0, tiled=True, **kw
                          ),
                          mesh=mesh,
                          in_specs=(P(_EP_AXES),),
                          out_specs=P(_EP_AXES),
                          check_vma=False,
                      )(z).astype(jnp.float32)
                      * w
                  )
              )
          )(flat).astype(jnp.float32)
      )

    g_ref = run_grad()
    np.testing.assert_array_equal(run_grad(fwd_method="rowwise@e4m3"), g_ref)
    g_exact = np.tile(np.asarray(w, np.float32), (n, *((1,) * (1 + len(feat_shape)))))
    for bwd_m, band in (("rowwise@e4m3", _E4M3_MEDIAN_BAND), ("rowwise@e5m2", _E5M2_MEDIAN_BAND)):
      self.assertTrue(_in_band(_stats(_row_rel(g_exact, run_grad(bwd_method=bwd_m)))[0], band))

    # Positive controls: broken combine (dropped scale or wrong split_axis) fails loudly.
    def _broken_no_scale_rs(z):
      q, _ = moe._a2a_quantize_rows(  # pylint: disable=protected-access
          z.reshape(-1, int(np.prod(feat_shape))), moe.A2aQuantSpec("rowwise", _E4M3)
      )
      parts = jax.lax.all_to_all(q.reshape(z.shape), _EP_AXES, 0, 0, tiled=True).astype(jnp.float32)
      return jnp.sum(parts.reshape((n, z.shape[0] // n, *z.shape[1:])), axis=0).astype(z.dtype)

    bad = np.asarray(
        jax.jit(
            jax.shard_map(_broken_no_scale_rs, mesh=mesh, in_specs=(P(_EP_AXES),), out_specs=P(_EP_AXES), check_vma=False)
        )(flat),
        np.float32,
    )
    self.assertGreater(_stats(_row_rel(exact, bad))[0], _BROKEN_MIN)


def _skip_if_no_tokamax_row_scale(test_case: absltest.TestCase) -> None:
  """Skips when running against Tokamax <= 0.0.18 without per-row lhs_scale / native FP8 gmm_fuser."""
  up_gmm, fuser = megablox_ops.tokamax_gmm_v2, megablox_ops.gmm_fuser
  if up_gmm is None or fuser is None or not hasattr(up_gmm, "FusedOutRefs") or not hasattr(fuser, "gmm_v2_fusible"):
    test_case.skipTest("Requires upstream tokamax > 0.0.18 with multi-output gmm_fuser (FusedOutRefs).")
  try:
    megablox_ops._require_upstream_row_lhs_scale(up_gmm, fuser)  # pylint: disable=protected-access
    megablox_ops._require_upstream_kwargs(  # pylint: disable=protected-access
        ("dequant_rhs_in_vmem", "rhs_dequant_dtype", "lhs_quant_block_size", "lhs_f32_scale"),
        getattr(up_gmm, "gmm_v2", None),
        getattr(fuser, "gmm_v2_fusible", None),
    )
  except NotImplementedError as exc:
    test_case.skipTest(str(exc))


class RoutedMoERingCollectivesAndLoweringTest(parameterized.TestCase):
  """Tests end-to-end RoutedMoE CPU parity (L0-L3 + broken controls) and TPU7x AOT lowering."""

  def _compile_layer(self, cfg, mesh, params, rest, x, *, need_jaxpr: bool = False):
    """Compiles forward + backward on a standalone `RoutedMoE` using abstract graphdef (no duplicate weight init)."""
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      graphdef, _, _ = nnx.split(nnx.eval_shape(lambda: _build_layer(cfg, mesh)), nnx.Param, ...)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def loss_fn(p, xx):
        out, lb_loss, _ = nnx.merge(graphdef, p, rest, copy=True)(xx)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        if lb_loss is not None:
          loss = loss + lb_loss.astype(jnp.float32)
        return loss, out

      grad_fn = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
      jaxpr_text = str(jax.make_jaxpr(grad_fn)(params, x)) if need_jaxpr else ""
      compiled = jax.jit(grad_fn).lower(params, x).compile()
    return compiled, jaxpr_text

  def _run_layer(self, cfg, mesh, params, rest, x, *, need_jaxpr: bool = False):
    """Runs compiled forward + backward on a standalone `RoutedMoE` layer."""
    compiled, jaxpr_text = self._compile_layer(cfg, mesh, params, rest, x, need_jaxpr=need_jaxpr)
    (loss, out), grads = compiled(params, x)
    return jax.device_get((loss, out, grads)), jaxpr_text

  def _assert_close(self, ref, new, *, out_should_change: bool):
    """Checks output precision band and gradient relative L2 error against baseline `ref`."""
    (lr, orf, gr), (ln, out_new, gn) = ref, new
    orf_f, onw_f = np.asarray(orf, np.float32), np.asarray(out_new, np.float32)
    if out_should_change:
      self.assertFalse(np.array_equal(orf_f, onw_f))
      med, _, mx = _stats(_row_rel(orf_f, onw_f))
      self.assertTrue(_in_band(med, _LAYER_MEDIAN_BAND), med)
      self.assertLessEqual(mx, _LAYER_MAX)
    else:
      np.testing.assert_array_equal(orf_f, onw_f)
    self.assertLess(abs(float(ln) - float(lr)) / abs(float(lr)), 5e-2)
    any_grad_changed = False
    for a, b in zip(jax.tree.leaves(gr), jax.tree.leaves(gn)):
      af, bf = np.asarray(a, np.float32), np.asarray(b, np.float32)
      self.assertTrue(np.all(np.isfinite(bf)))
      any_grad_changed |= not np.array_equal(af, bf)
      if np.linalg.norm(af) > 0:
        self.assertLess(float(np.linalg.norm(bf - af) / np.linalg.norm(af)), _GRAD_REL_MAX)
    self.assertTrue(any_grad_changed)

  def test_routed_moe_dispatch_combine_fwd_bwd_and_broken_control(self):
    cfg_off = _pycfg()
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_off), cfg_off.mesh_axes)
    batch = int(cfg_off.per_device_batch_size * jax.device_count())
    x = jax.random.normal(jax.random.PRNGKey(7), (batch, _SEQ, _EMB), jnp.bfloat16)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_off.logical_axis_rules):
      _, params, rest = nnx.split(nnx.jit(lambda: _build_layer(cfg_off, mesh))(), nnx.Param, ...)

    # L0: baseline deterministic bit-identical (reuse single compiled executable).
    compiled_off, text_off = self._compile_layer(cfg_off, mesh, params, rest, x, need_jaxpr=True)
    (l0, o0), g0 = compiled_off(params, x)
    (l1, o1), g1 = compiled_off(params, x)
    ref = jax.device_get((l0, o0, g0))
    ref2 = jax.device_get((l1, o1, g1))
    np.testing.assert_array_equal(np.asarray(ref[1], np.float32), np.asarray(ref2[1], np.float32))
    self.assertEqual(len(re.findall(r"f8_e4m3fn", text_off)), 0)

    # L1: dispatch fwd rowwise@e4m3.
    res_disp, text_disp = self._run_layer(
        _pycfg(moe_quantize_dispatch_fwd_method="rowwise@e4m3"), mesh, params, rest, x, need_jaxpr=True
    )
    self._assert_close(ref, res_disp, out_should_change=True)
    self.assertGreaterEqual(len(re.findall(r"f8_e4m3fn\[[^\]]*\] = all_gather", text_disp)), cfg_off.num_moe_token_chunks)

    # L2: combine fwd rowwise@e4m3 (a2a) + combine bwd rowwise@e4m3.
    res_comb, text_comb = self._run_layer(
        _pycfg(moe_quantize_combine_fwd_method="rowwise@e4m3"), mesh, params, rest, x, need_jaxpr=True
    )
    self._assert_close(ref, res_comb, out_should_change=True)
    self.assertGreater(text_comb.count("all_to_all"), text_off.count("all_to_all"))

    res_cbwd, _ = self._run_layer(_pycfg(moe_quantize_combine_bwd_method="rowwise@e4m3"), mesh, params, rest, x)
    self._assert_close(ref, res_cbwd, out_should_change=False)

    # L3: broken scale-drop positive control fails the precision gate.
    def _broken_disp(z, axis_name, all_gather_fn, *, method, defer_dequant=False):
      del axis_name, method, defer_dequant
      q, _ = moe._a2a_quantize_rows(  # pylint: disable=protected-access
          z.reshape(-1, _EMB), moe.A2aQuantSpec("rowwise", _E4M3)
      )
      return all_gather_fn(q.reshape(z.shape)).astype(z.dtype)

    with mock.patch.object(moe, "_ep_quantized_token_all_gather", _broken_disp):
      bad, _ = self._run_layer(_pycfg(moe_quantize_dispatch_fwd_method="rowwise@e4m3"), mesh, params, rest, x)
    self.assertGreater(_stats(_row_rel(np.asarray(ref[1], np.float32), np.asarray(bad[1], np.float32)))[0], _BROKEN_MIN)

  def test_tpu7x_lowering_1byte_ragged_gather_multi_k_gmm_silu_and_routed_moe(self):
    _skip_if_no_tokamax_row_scale(self)
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    single_mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(single_mesh):
      idx = jax.ShapeDtypeStruct((512,), jnp.int32)
      rg_fp8_mlir = (
          jax.jit(lambda a, i: ragged_gather.ragged_gather(a, i, jnp.array(0), jnp.array(256)))
          .trace(jax.ShapeDtypeStruct((256, 256), _E4M3), idx)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("sc_ragged_gather", rg_fp8_mlir)
      self.assertIn("ui8", rg_fp8_mlir)
      # Non-32-aligned input rows (250), non-block-divisible out_size (400), and partial window [37, 310).
      rg_fp8_unaligned_mlir = (
          jax.jit(lambda a, i: ragged_gather.ragged_gather(a, i, jnp.array(37), jnp.array(310)))
          .trace(jax.ShapeDtypeStruct((250, 256), _E4M3), jax.ShapeDtypeStruct((400,), jnp.int32))
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("sc_ragged_gather", rg_fp8_unaligned_mlir)
      self.assertIn("ui8", rg_fp8_unaligned_mlir)
      rg_bf16_mlir = (
          jax.jit(lambda a, i: ragged_gather.ragged_gather(a, i, jnp.array(0), jnp.array(256)))
          .trace(jax.ShapeDtypeStruct((256, 256), jnp.bfloat16), idx)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("sc_ragged_gather", rg_bf16_mlir)
      self.assertNotIn("ui8", rg_bf16_mlir)

      ste_lhs = quantizations.Fp8SteTokens(
          ste=jax.ShapeDtypeStruct((512, 256), jnp.bfloat16),
          codes=jax.ShapeDtypeStruct((512, 256), _E4M3),
          scale=jax.ShapeDtypeStruct((512, 1), jnp.float32),
          dtype=jnp.dtype(jnp.bfloat16),
      )
      wi_rhs = quantizations.Fp8SteWeight(
          ste=jax.ShapeDtypeStruct((4, 256, 512), jnp.bfloat16),
          codes=jax.ShapeDtypeStruct((4, 256, 512), _E4M3),
          scale=jax.ShapeDtypeStruct((4, 1, 512), jnp.float32),
          dtype=jnp.dtype(jnp.bfloat16),
          native=True,
          vmem_dlhs=True,
      )
      gs = jax.ShapeDtypeStruct((4,), jnp.int32)
      wi_tiling = (256, 128, 512, 256, 256, 256, 256, 256, 256)

      def wi_loss(lhs_tok, rhs_w, g):
        act, gate, up = megablox_ops.gmm_silu(
            lhs_tok,
            rhs_w,
            g,
            preferred_element_type=jnp.bfloat16,
            tiling=wi_tiling,
            return_pre_act=True,
            use_dlhs_transpose_rhs=True,
        )
        return jnp.sum(act.astype(jnp.float32)) + jnp.sum(gate.astype(jnp.float32) + up.astype(jnp.float32))

      wi_mlir = (
          jax.jit(jax.value_and_grad(wi_loss, argnums=(0, 1)))
          .trace(ste_lhs, wi_rhs, gs)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn("tk_128", wi_mlir)
      self.assertIn("rhs_contract_dequant", wi_mlir)

    # Full standalone RoutedMoE TPU7x lowering with deferred Fp8SteTokens + multi-K wi (512 on emb=1024) + combine fwd.
    # ragged_buffer_factor=2.5 produces buffer_size=160 (not divisible by tile_m=128), exercising Fp8SteTokens padding.
    cfg = _pycfg(
        base_emb_dim=1024,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_gmm_v2_heuristic_tiling=False,
        prefuse_moe_weights=True,
        moe_unsliced_prefused_wi=True,
        fp8_moe_fake_quant=True,
        moe_fp8_fake_quant_hoist="gather8_vmem",
        moe_fp8_native_fwd=True,
        moe_quantize_dispatch_fwd_method="rowwise",
        moe_quantize_combine_fwd_method="rowwise",
        moe_gmm_fusion_mode="swiglu_fwd_bwd",
        moe_gmm_v2_dlhs_transpose_rhs=True,
        wi_tile_fwd_embed_dim=512,
        wi_tile_fwd_mlp_dim=2 * _MOE_MLP,
        wo_tile_fwd_mlp_dim=_MOE_MLP,
        wo_tile_dlhs_mlp_dim=_MOE_MLP,
        ragged_buffer_factor=2.5,
        num_moe_token_chunks=1,
        moe_ring_pipeline_mode="none",
        use_random_routing=False,
    )
    axis_sizes = {a: 1 for a in cfg.mesh_axes} | {"context": 2, "expert": 2}
    tpu_mesh = jax.sharding.AbstractMesh(
        tuple(axis_sizes.values()),
        tuple(axis_sizes),
        axis_types=(AxisType.Auto,) * len(axis_sizes),
        abstract_device=tpu_dev,
    )
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      abs_layer = nnx.eval_shape(
          lambda: moe.RoutedMoE(
              config=cfg,
              num_experts=_EXPERTS,
              num_experts_per_tok=_TOP_K,
              mesh=tpu_mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=_MOE_MLP,
              weight_dtype=cfg.weight_dtype,
              dtype=cfg.dtype,
              rngs=nnx.Rngs(params=0),
          )
      )
    graphdef, abs_params, rest = nnx.split(abs_layer, nnx.Param, ...)
    shardings = sharding.nnx_construct_named_sharding(abs_params, tpu_mesh)
    abs_params = jax.tree.map(lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s), abs_params, shardings)
    x_abs = jax.ShapeDtypeStruct((4, _SEQ, 1024), jnp.bfloat16)

    def moe_loss(p, xx):
      layer = nnx.merge(graphdef, p, rest, copy=True)
      per_w = {
          "wi": jnp.max(jnp.abs(jax.lax.stop_gradient(layer.wi[...].astype(cfg.dtype))), axis=1, keepdims=True),
          "wo": jnp.max(jnp.abs(jax.lax.stop_gradient(layer.wo[...].astype(cfg.dtype))), axis=1, keepdims=True),
      }
      with moe.fp8_hoisted_absmax_attached(layer, [()], [per_w]):
        out, lb_loss, _ = layer(xx)
      return jnp.sum(out.astype(jnp.float32)) + (0.0 if lb_loss is None else lb_loss.astype(jnp.float32))

    with jax.sharding.use_abstract_mesh(tpu_mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      moe_jaxpr = str(jax.make_jaxpr(moe_loss)(abs_params, x_abs))
      moe_mlir = (
          jax.jit(jax.value_and_grad(moe_loss)).trace(abs_params, x_abs).lower(lowering_platforms=("tpu",)).as_text()
      )
    # Custom-remat `moe_x_sorted` tags only compact f8_e4m3fn codes and f32 scale (never full-size bf16 `ste`).
    remat_lines = [line for line in moe_jaxpr.splitlines() if "name[name=moe_x_sorted]" in line]
    self.assertTrue(any("f8_e4m3fn[160,1024]" in line for line in remat_lines), remat_lines)
    self.assertTrue(any("f32[160,1]" in line for line in remat_lines), remat_lines)
    self.assertFalse(any("bf16[160,1024]" in line for line in remat_lines), remat_lines)
    self.assertIn("sc_ragged_gather", moe_mlir)
    self.assertIn("ui8", moe_mlir)
    self.assertIn("tk_512", moe_mlir)
    self.assertIn("rhs_contract_dequant", moe_mlir)


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class RingQuantizedCollectivesTpuTest(parameterized.TestCase):
  """Live TPU7x hardware parity tests for 1-byte ragged_gather and multi-K-tile Fp8SteTokens gmm_silu."""

  def test_tpu7x_1byte_ragged_gather_and_multi_k_gmm_silu_parity(self):
    if jax.devices()[0].platform != "tpu":
      self.skipTest("Requires TPU devices.")
    _skip_if_no_tokamax_row_scale(self)
    rng = np.random.default_rng(19)
    # 1. Live 1-byte SparseCore ragged_gather matches JAX indexing bit-for-bit (aligned full + unaligned partial).
    x_fp8 = jnp.asarray(rng.standard_normal((256, 256)) * 0.5, jnp.float8_e4m3fn)
    indices = jnp.asarray(rng.integers(0, 256, size=(512,), dtype=np.int32))
    got_rg = jax.jit(lambda a, i: ragged_gather.ragged_gather(a, i, jnp.int32(0), jnp.int32(512)))(x_fp8, indices)
    self.assertEqual(got_rg.dtype, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_rg, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(x_fp8[indices], jnp.uint8)),
    )
    x_fp8_unaligned = jnp.asarray(rng.standard_normal((250, 256)) * 0.5, jnp.float8_e4m3fn)
    idx_unaligned = jnp.asarray(rng.integers(0, 250, size=(400,), dtype=np.int32))
    got_partial = jax.jit(lambda a, i: ragged_gather.ragged_gather(a, i, jnp.int32(37), jnp.int32(310)))(
        x_fp8_unaligned, idx_unaligned
    )
    self.assertEqual(got_partial.dtype, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_partial[37:310], jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(x_fp8_unaligned[idx_unaligned[37:310]], jnp.uint8)),
    )

    # 2. Multi-K-tile pre-quantized gmm_silu(Fp8SteTokens, Fp8SteWeight(native=True)) fwd + bwd parity vs pure-JAX STE.
    # Use multi-decade per-row token scales, uneven/empty groups, and a random upstream cotangent.
    w_wi = jnp.asarray(rng.standard_normal((4, 512, 2 * 256)) * 0.02, jnp.bfloat16)
    tokens = _spread_rows(jax.random.PRNGKey(23), (256, 512), jnp.bfloat16)
    dout = jnp.asarray(rng.standard_normal((256, 256)) * 0.5, jnp.bfloat16)
    spec = moe._parse_a2a_quant_method("rowwise@e4m3", _E4M3)  # pylint: disable=protected-access

    @jax.jit
    def _prep_quant(tok_in, w_in):
      c_w, s_w = quantizations.quantize_weight_codes_per_channel(w_in)
      t_q, t_s = moe._a2a_quantize_rows(tok_in, spec)  # pylint: disable=protected-access
      return c_w, s_w, t_q, t_s

    c_wi, s_wi, tok_q, tok_s = _prep_quant(tokens, w_wi)
    gs = jnp.array([0, 37, 91, 128], jnp.int32)
    wi_tiling = (128, 256, 512, 128, 256, 256, 128, 256, 256)

    def fwd_loss(t_in, w_in):
      ste = quantizations.Fp8SteTokens(ste=t_in, codes=tok_q, scale=tok_s, dtype=jnp.dtype(jnp.bfloat16))
      rhs = quantizations.Fp8SteWeight(
          ste=w_in, codes=c_wi, scale=s_wi, dtype=jnp.dtype(jnp.bfloat16), native=True, vmem_dlhs=True
      )
      act = megablox_ops.gmm_silu(
          ste, rhs, gs, preferred_element_type=jnp.bfloat16, tiling=wi_tiling, use_dlhs_transpose_rhs=True
      )
      return jnp.sum(act.astype(jnp.float32) * dout.astype(jnp.float32)), act

    (_, out_act), (g_tok, g_w) = jax.jit(jax.value_and_grad(fwd_loss, argnums=(0, 1), has_aux=True))(tokens, w_wi)
    for arr in (out_act, g_tok, g_w):
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(arr, np.float32)))))

    # Pure-JAX STE reference on dequantized (tok_q * tok_s) x (c_wi * s_wi) with identical upstream cotangent.
    def ref_loss(t_in, w_in):
      with jax.default_matmul_precision("highest"):
        x_deq = moe._a2a_dequantize_rows(tok_q, tok_s, jnp.float32)  # pylint: disable=protected-access
        w_deq = c_wi.astype(jnp.float32) * s_wi
        t_f32, w_f32 = t_in.astype(jnp.float32), w_in.astype(jnp.float32)
        x_ste = jax.lax.stop_gradient(x_deq) + (t_f32 - jax.lax.stop_gradient(t_f32))
        w_ste = jax.lax.stop_gradient(w_deq) + (w_f32 - jax.lax.stop_gradient(w_f32))
        ref_h = jax.lax.ragged_dot(x_ste, w_ste, group_sizes=gs)
        ref_gate, ref_up = jnp.split(ref_h, 2, axis=-1)
        ref_act = jax.nn.silu(ref_gate) * ref_up
        return jnp.sum(ref_act * dout.astype(jnp.float32)), ref_act.astype(jnp.bfloat16)

    (_, ref_act), (ref_g_tok, ref_g_w) = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1), has_aux=True))(tokens, w_wi)

    def _rel_l2(got, want):
      g_f, w_f = np.asarray(got, np.float32), np.asarray(want, np.float32)
      return float(np.linalg.norm(g_f - w_f) / np.linalg.norm(w_f))

    diffs = {
        "out_act": _rel_l2(out_act, ref_act),
        "g_tok": _rel_l2(g_tok, ref_g_tok),
        "g_w": _rel_l2(g_w, ref_g_w),
    }
    for name, limit in (("out_act", 1e-2), ("g_tok", 2e-2), ("g_w", 2e-2)):
      self.assertLess(diffs[name], limit, f"{name} exceeded {limit}: {diffs}")


if __name__ == "__main__":
  absltest.main()
