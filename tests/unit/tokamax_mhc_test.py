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
"""Unit and Ghostfish TPU parity tests for `use_tokamax_mhc`."""

import contextlib
import os
import sys
import unittest
from unittest import mock

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

# pylint: disable=wrong-import-position,g-import-not-at-top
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
from maxtext.common.common_types import HyperConnectionType
from maxtext.common.common_types import MODEL_MODE_PREFILL
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import attention_deepseek41
from maxtext.layers import mhc
from maxtext.layers import moe
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils.sharding import nnx_construct_named_sharding
from tests.utils.test_helpers import get_test_config_path
import numpy as np

# pylint: enable=wrong-import-position,g-import-not-at-top


try:
  from tokamax.ops.experimental import tpu as _tk_exp  # pylint: disable=g-import-not-at-top

  _HAS_TOKAMAX_MHC_LITE = all(
      hasattr(_tk_exp, attr) for attr in ("mhc_lite_pre", "mhc_lite_post", "MhcLiteKernelConfig", "MhcLiteWeights")
  )
except ImportError:
  _HAS_TOKAMAX_MHC_LITE = False

try:
  from tokamax import ops as _tk_ops  # pylint: disable=g-import-not-at-top

  _HAS_TOKAMAX_MHC_DS41 = all(hasattr(_tk_ops, attr) for attr in ("mhc_pre", "mhc_fused_post_pre", "mhc_post"))
except ImportError:
  _HAS_TOKAMAX_MHC_DS41 = False


def _to_f32(a):
  """Transfers a JAX array to host as a float32 NumPy array."""
  return np.asarray(jax.device_get(a), np.float32)


def _mhc_cfg(**kw):
  """Builds a minimal mHC-lite MaxText config for unit tests."""
  base = {
      "run_name": "tokamax_mhc_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "model_name": "deepseek-custom",
      "override_model_config": True,
      "decoder_block": "deepseek",
      "attention": "dot_product",
      "dtype": "bfloat16",
      "weight_dtype": "bfloat16",
      "per_device_batch_size": 2.0,
      "max_target_length": 128,
      "max_prefill_predict_length": 128,
      "base_emb_dim": 128,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "megablox": False,
      "engram_layers": [],
      "mhc_expansion_rate": 4,
      "enable_mhc_lite": True,
  }
  base.update(kw)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **base)


def _ds41_cfg(**kw):
  """Builds a minimal DeepSeek-V4.1 MaxText config for unit tests."""
  base = {
      "run_name": "tokamax_mhc_ds41_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "model_name": "deepseek4.1-flash-mini",
      "override_model_config": True,
      "dtype": "bfloat16",
      "weight_dtype": "bfloat16",
      "matmul_precision": "highest",
      "per_device_batch_size": 2.0,
      "max_target_length": 64,
      "max_prefill_predict_length": 64,
      "packing": False,
      "base_emb_dim": 128,
      "base_num_query_heads": 4,
      "head_dim": 32,
      "qk_rope_head_dim": 8,
      "q_lora_rank": 16,
      "o_groups": 2,
      "o_lora_rank": 8,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "megablox": False,
      "sparse_matmul": False,
      "sliding_window_size": 8,
      "base_num_decoder_layers": 2,
      "compress_ratios": [0, 0],
      "ds41_kv_source_layers": [],
      "ds41_index_source_layers": [],
      "ds41_candidate_source_layer": -1,
      "ds41_engram_layers": [],
  }
  base.update(kw)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **base)


class TokamaxMhcTest(parameterized.TestCase):
  """Config guards, mHC-lite Fwd+Bwd parity, and DeepSeek-V4.1 prefill parity."""

  def test_config_and_train_guards(self):
    """Verifies config validation and DeepSeek-V4.1 train-mode rejection."""
    self.assertFalse(_mhc_cfg().use_tokamax_mhc)
    self.assertFalse(_ds41_cfg().use_tokamax_mhc)
    with self.assertRaisesRegex(ValueError, "incompatible"):
      _mhc_cfg(use_tokamax_mhc=True, use_mhc_pallas_kernel=True)
    with self.assertRaisesRegex(ValueError, "incompatible"):
      config_types.ManifoldConstrainedHyperConnections(mhc_expansion_rate=4, use_tokamax_mhc=True, te_mhc=True)
    with self.assertRaisesRegex(ValueError, "incompatible"):
      _mhc_cfg(use_tokamax_mhc=True, mhc_split_axis_contraction=True)
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      _mhc_cfg(use_tokamax_mhc=True, dtype="float32", weight_dtype="float32")
    with self.assertRaisesRegex(ValueError, "enable_mhc_lite=True"):
      _mhc_cfg(use_tokamax_mhc=True, enable_mhc_lite=False)
    with self.assertRaisesRegex(ValueError, "mhc_expansion_rate=4"):
      _mhc_cfg(use_tokamax_mhc=True, mhc_expansion_rate=2)

    cfg_ds = _ds41_cfg(use_tokamax_mhc=True)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ds), cfg_ds.mesh_axes)
    with self.assertRaisesRegex(ValueError, "forward/inference modes only"):
      deepseek41.DeepSeek41DecoderLayer(
          cfg_ds, mesh, MODEL_MODE_TRAIN, deepseek41.build_layer_specs(cfg_ds)[0], rngs=nnx.Rngs(0)
      )

  @unittest.skipUnless(_HAS_TOKAMAX_MHC_LITE, "Requires tokamax with experimental mhc_lite ops.")
  @parameterized.named_parameters(("ShardedD128", 128, 2), ("WideD4096", 4096, 1))
  def test_mhc_lite_vjp_parity(self, dim, batch):
    """Checks forward and backward parity of Tokamax mHC-lite against XLA."""
    if dim >= 4096 and jax.default_backend() != "tpu":
      self.skipTest("Wide-hidden D=4096 VMEM-capped parity runs on TPU.")
    devs = jax.devices()
    dp, tp = (2, 2) if (batch >= 2 and len(devs) >= 4) else ((2, 1) if (batch >= 2 and len(devs) >= 2) else (1, 1))
    mesh_ref = Mesh(np.asarray(devs[:1]), ("data",))
    mesh_tk = Mesh(np.asarray(devs[: dp * tp]).reshape(dp, tp), ("data", "tensor"))
    cfg_ref = _mhc_cfg(use_tokamax_mhc=False, base_emb_dim=dim, per_device_batch_size=float(batch))
    cfg_tk = _mhc_cfg(
        use_tokamax_mhc=True,
        base_emb_dim=dim,
        per_device_batch_size=float(batch),
        ici_data_parallelism=dp,
        ici_tensor_parallelism=tp,
    )
    x = jax.random.normal(jax.random.PRNGKey(11), (batch, 128, 4, dim), dtype=jnp.bfloat16)
    cot = jax.random.normal(jax.random.PRNGKey(12), x.shape, dtype=jnp.bfloat16) * (128.0 / dim)

    def run_vjp(cfg, mesh, sharded):
      rngs = nnx.Rngs(params=jax.random.key(0), dropout=jax.random.key(42))
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        mod = mhc.ManifoldConstrainedHyperConnections(cfg, dim, mesh, rngs)
        norm = RMSNorm(
            dim,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            kernel_axes=("norm",),
            epsilon=cfg.normalization_layer_epsilon,
            rngs=rngs,
        )
        gdef, params, rest = nnx.split(mod, nnx.Param, ...)
        x_in, cot_in = x, cot
        if sharded:
          params = jax.device_put(params, nnx_construct_named_sharding(params, mesh))
          sh = NamedSharding(mesh, P("data" if dp > 1 else None, None, None, None))
          x_in, cot_in = jax.device_put(x, sh), jax.device_put(cot, sh)

        def loss_fn(p, r, inp, c):
          out, _ = nnx.merge(gdef, p, r)(
              norm, lambda inputs: jax.nn.silu(inputs) * 0.5, x=inp, mhc_type=HyperConnectionType.MLP_DENSE
          )
          return jnp.sum(out.astype(jnp.float32) * c.astype(jnp.float32)), out

        fn = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 2), has_aux=True))
        if sharded and jax.default_backend() == "tpu":
          self.assertIn("tpu_custom_call", fn.lower(params, rest, x_in, cot_in).as_text())
        (_, out), (grads, dx) = fn(params, rest, x_in, cot_in)
      return out, dx, grads

    out_r, dx_r, g_r = run_vjp(cfg_ref, mesh_ref, False)
    out_t, dx_t, g_t = run_vjp(cfg_tk, mesh_tk, True)
    np.testing.assert_allclose(_to_f32(out_t), _to_f32(out_r), rtol=3e-2, atol=3e-2)
    np.testing.assert_allclose(_to_f32(dx_t), _to_f32(dx_r), rtol=5e-2, atol=5e-2)
    for (p, gt), (_, gr) in zip(jax.tree_util.tree_leaves_with_path(g_t), jax.tree_util.tree_leaves_with_path(g_r)):
      gt_np, gr_np = _to_f32(gt), _to_f32(gr)
      np.testing.assert_allclose(
          gt_np, gr_np, rtol=5e-2, atol=5e-2 * max(float(np.max(np.abs(gr_np))), 1.0), err_msg=jax.tree_util.keystr(p)
      )

  @unittest.skipUnless(_HAS_TOKAMAX_MHC_DS41, "Requires tokamax with mhc_pre/mhc_fused_post_pre/mhc_post ops.")
  @parameterized.named_parameters(("Auto", False), ("Explicit", True))
  def test_deepseek41_prefill_parity(self, explicit):
    """Checks 2-layer DeepSeek-V4.1 prefill parity under Auto and Explicit sharding."""
    devs = jax.devices()
    dp = 2 if len(devs) >= 2 else 1
    cp = 2 if (explicit and len(devs) >= 4) else 1
    mesh_ref = Mesh(np.asarray(devs[:1]), ("data",))
    if explicit:
      mesh_tk = Mesh(
          np.asarray(devs[: dp * cp]).reshape(dp, cp),
          ("data", "context"),
          axis_types=(AxisType.Explicit, AxisType.Explicit),
      )
    else:
      mesh_tk = Mesh(np.asarray(devs[:dp]), ("data",))

    cfg_ref = _ds41_cfg(use_tokamax_mhc=False, ici_data_parallelism=1, ici_context_parallelism=1)
    cfg_tk = _ds41_cfg(use_tokamax_mhc=True, ici_data_parallelism=dp, ici_context_parallelism=cp)
    if explicit:
      object.__getattribute__(cfg_tk, "_flat_config")["shard_mode"] = config_types.ShardMode.EXPLICIT
    specs = deepseek41.build_layer_specs(cfg_ref)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(21), 3)
    emb = jax.random.normal(k1, (2, 64, 128), dtype=jnp.bfloat16) * 0.5
    toks = jax.random.randint(k2, (2, 64), 1, 100, dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(64, dtype=jnp.int32)[None, :], (2, 64))
    idx = jnp.arange(64, dtype=jnp.int32)
    fre = jnp.broadcast_to(jnp.stack([idx % 4, (idx + 1) % 4], -1)[None], (2, 64, 2))

    def build_and_run(cfg, mesh, is_exp, check_tpu):
      rules = (("embed", None), ("norm", ())) if is_exp else cfg.logical_axis_rules
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(rules):
        layers = []
        for i in range(2):
          layer = deepseek41.DeepSeek41DecoderLayer(
              cfg, mesh, MODEL_MODE_PREFILL, specs[i], rngs=nnx.Rngs(params=100 + i)
          )
          for attr, s in (("hc_attn_base", 0), ("hc_ffn_base", 1)):
            p = getattr(layer, attr)
            p[...] = (0.15 * jax.random.normal(jax.random.fold_in(k3, 2 * i + s), p.shape)).astype(jnp.float32)
          layers.append(layer)
        gdefs, states = zip(*(nnx.split(l) for l in layers))
        e_in, p_in, t_in = emb, pos, toks
        if is_exp:
          states = tuple(jax.device_put(st, nnx_construct_named_sharding(st, mesh)) for st in states)
          s_ax = "context" if cp > 1 else None
          e_in = jax.device_put(emb, NamedSharding(mesh, P("data", s_ax, None)))
          p_in = jax.device_put(pos, NamedSharding(mesh, P("data", s_ax)))
          t_in = jax.device_put(toks, NamedSharding(mesh, P("data", s_ax)))

        def _unshifted_xla_layer(layer, c, po, tk, **kw):
          h = c["h"]
          shared = {k: v for k, v in c.items() if k in deepseek41.SHARED_STATE_KEYS}
          attn_pre, attn_post, attn_comb = layer.hc_mixes(h, "hc_attn")
          x = layer.pre_self_attention_layer_norm(layer.hc_pre(h, attn_pre))
          x, updates = layer.self_attention(x, po, shared)
          h = layer.hc_post(x, h, attn_post, attn_comb)
          ffn_pre, ffn_post, ffn_comb = layer.hc_mixes(h, "hc_ffn")
          x = layer.post_self_attention_layer_norm(layer.hc_pre(h, ffn_pre))
          x, _, _ = layer.mlp(x, forced_routed_experts=kw.get("forced_routed_experts"))
          return {**c, **updates, "h": layer.hc_post(x, h, ffn_post, ffn_comb)}

        def fwd(st0, st1, y, po, tk):
          c = deepseek41.initial_carry(y, cfg.mhc_expansion_rate)
          if is_exp:
            c["pre_mix"] = jax.sharding.reshard(c["pre_mix"], NamedSharding(mesh, P("data", None, None)))
          kw = {} if is_exp else {"forced_routed_experts": fre}
          l0, l1 = nnx.merge(gdefs[0], st0), nnx.merge(gdefs[1], st1)
          if cfg.use_tokamax_mhc:
            c = l1(l0(c, po, tk, **kw), po, tk, **kw)
          else:
            c = _unshifted_xla_layer(l1, _unshifted_xla_layer(l0, c, po, tk, **kw), po, tk, **kw)
          return c["h"]

        fn = jax.jit(fwd)
        if check_tpu and jax.default_backend() == "tpu":
          self.assertIn("tpu_custom_call", fn.lower(states[0], states[1], e_in, p_in, t_in).as_text())
        return fn(states[0], states[1], e_in, p_in, t_in)

    ctx = (
        mock.patch.object(attention_deepseek41.DeepSeek41Attention, "__call__", lambda self, x, *a, **kw: (x * 0.5, {}))
        if explicit
        else contextlib.nullcontext()
    )
    ctx_moe = (
        mock.patch.object(
            moe.RoutedAndSharedMoE, "__call__", lambda self, x, *a, **kw: (jax.nn.silu(x) * 0.5, None, None)
        )
        if explicit
        else contextlib.nullcontext()
    )
    with ctx, ctx_moe:
      h_ref = build_and_run(cfg_ref, mesh_ref, False, False)
      h_tk = build_and_run(cfg_tk, mesh_tk, explicit, not explicit)
    h_tk_np, h_ref_np = _to_f32(h_tk), _to_f32(h_ref)
    np.testing.assert_allclose(h_tk_np, h_ref_np, rtol=3e-2, atol=6e-2)
    self.assertLess(np.linalg.norm(h_tk_np - h_ref_np) / (np.linalg.norm(h_ref_np) + 1e-12), 1.5e-2)


if __name__ == "__main__":
  absltest.main()
