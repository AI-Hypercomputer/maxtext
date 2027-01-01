# Copyright 2023–2027 Google LLC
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

"""Unit tests for VPU-native Pallas iHC kernels (`ihc_kernels.py`) and `Hy4HyperConnection`."""

from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.kernels.mhc import ihc_kernels
from maxtext.models import hy4
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


_BATCH = 2
_SEQ_LEN = 64
_STREAMS = 4
_DIM = 256


def _make_config(*, use_mhc_pallas_kernel=True, base_emb_dim=_DIM, max_target_length=_SEQ_LEN, **overrides):
  """Builds a small HY4 config on a 4-device `(fsdp=2, context=2)` mesh."""
  kwargs = {
      "run_name": "ihc_kernels_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
      "decoder_block": "hy4",
      "mhc_expansion_rate": _STREAMS,
      "enable_mhc_lite": False,
      "use_mhc_pallas_kernel": use_mhc_pallas_kernel,
      "ici_fsdp_parallelism": 2,
      "ici_context_parallelism": 2,
      "per_device_batch_size": 0.5,
      "max_target_length": max_target_length,
      "base_emb_dim": base_emb_dim,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "dtype": "bfloat16",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _rel_l2(a, b):
  a_f = np.asarray(a, dtype=np.float32)
  b_f = np.asarray(b, dtype=np.float32)
  return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-8))


class IhcKernelsTest(absltest.TestCase):
  """Tests VPU-native FP32 Pallas iHC kernels and `Hy4HyperConnection` wiring."""

  def test_config_validation(self):
    cfg_hy4 = _make_config(use_mhc_pallas_kernel=True)
    self.assertTrue(cfg_hy4.use_mhc_pallas_kernel)

    with self.assertRaisesRegex(ValueError, "use_mhc_pallas_kernel=True requires enable_mhc_lite=True"):
      _make_config(decoder_block="llama2", use_mhc_pallas_kernel=True, enable_mhc_lite=False)

  def test_ihc_pallas_forward_and_grad_parity_4dev(self):
    """4-device sharded forward + full VJP parity between Pallas iHC (interpret) and pure JAX."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(use_mhc_pallas_kernel=True)
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      hc = hy4.Hy4HyperConnection(cfg, mesh=mesh, rngs=nnx.Rngs(params=0))
      key_x, key_w, key_c = jax.random.split(jax.random.PRNGKey(42), 3)
      x_np = np.asarray(jax.random.normal(key_x, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16))
      w_np = np.asarray(jax.random.normal(key_w, (_DIM, _DIM), jnp.float32) * 0.05)
      cot_np = np.asarray(jax.random.normal(key_c, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16))

      x_sh = jax.device_put(
          x_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      cot_sh = jax.device_put(
          cot_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      w_sh = jax.device_put(w_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
      fn_sh = jax.device_put(hc.fn[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
      sc_sh = jax.device_put(hc.scale[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
      bs_sh = jax.device_put(hc.base[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
      token_pspec = jax.sharding.PartitionSpec("fsdp", "context", None)

      graphdef, params, rest = nnx.split(hc, nnx.Param, ...)

      def ref_loss(x_in, fn_in, sc_in, bs_in, w_in):
        params_in = nnx.State({"fn": fn_in, "scale": sc_in, "base": bs_in})
        hc_ref = nnx.merge(graphdef, params_in, rest)
        branch_in, post = hc_ref.compute_pre_post(x_in)
        branch_out = (branch_in.astype(jnp.float32) @ w_in).astype(jnp.bfloat16)
        out = hc_ref.apply_residual(x_in, branch_out, post)
        return jnp.sum(out.astype(jnp.float32) * cot_sh.astype(jnp.float32)), (branch_in, out)

      del params

      def pallas_loss(x_in, fn_in, sc_in, bs_in, w_in):
        branch_in, apply_post = ihc_kernels.ihc_pre_and_post_sharded(
            x_in,
            fn_in,
            sc_in,
            bs_in,
            mesh=mesh,
            token_pspec=token_pspec,
            streams=_STREAMS,
            dim=_DIM,
            norm_eps=hc.rms_norm_eps,
            eps=hc.hc_eps,
            post_magnitude=hc.hc_magnitude,
            report_cost_estimate=False,
            interpret=True,
        )
        branch_out = (branch_in.astype(jnp.float32) @ w_in).astype(jnp.bfloat16)
        out = apply_post(branch_out)
        return jnp.sum(out.astype(jnp.float32) * cot_sh.astype(jnp.float32)), (branch_in, out)

      (_, (bin_ref, out_ref)), grads_ref = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          x_sh, fn_sh, sc_sh, bs_sh, w_sh
      )
      (_, (bin_pal, out_pal)), grads_pal = jax.jit(
          jax.value_and_grad(pallas_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)
      )(x_sh, fn_sh, sc_sh, bs_sh, w_sh)

    self.assertLess(_rel_l2(bin_pal, bin_ref), 1e-2)
    self.assertLess(_rel_l2(out_pal, out_ref), 1e-2)
    for name, g_pal, g_ref in zip(("dx", "dfn", "dscale", "dbase", "dw"), grads_pal, grads_ref):
      err = _rel_l2(g_pal, g_ref)
      self.assertTrue(np.isfinite(np.asarray(g_pal, dtype=np.float32)).all(), f"{name} has non-finite values")
      self.assertLess(err, 1e-2, f"{name} rel_l2={err:.3e}")

  def test_hy4_hyper_connection_fused_pre_post_and_fallbacks(self):
    """Checks `Hy4HyperConnection.fused_pre_post` dispatch and eligibility fallbacks."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(use_mhc_pallas_kernel=True)
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      hc = hy4.Hy4HyperConnection(cfg, mesh=mesh, rngs=nnx.Rngs(params=1))
      x = jax.random.normal(jax.random.PRNGKey(3), (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16)
      x_sh = jax.device_put(
          x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )

      # Verify forward + full value_and_grad parity through `Hy4HyperConnection.fused_pre_post`
      # (returning forward outputs via `has_aux=True` to avoid duplicate interpret execution).
      cot = jax.random.normal(jax.random.PRNGKey(4), x.shape, jnp.float32)
      cot_sh = jax.device_put(
          cot, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      graphdef, params, rest = nnx.split(hc, nnx.Param, ...)

      def _hc_loss(p, x_in, use_fused, mode):
        m = nnx.merge(graphdef, p, rest)
        if use_fused:
          fused_res = m.fused_pre_post(x_in, model_mode=mode, interpret=True)
          assert fused_res is not None
          b_in, post_fn = fused_res
          out = post_fn(b_in)
        else:
          b_in, post = m.compute_pre_post(x_in)
          out = m.apply_residual(x_in, b_in, post)
        return jnp.sum(out.astype(jnp.float32) * cot_sh), (b_in, out)

      hc_value_and_grad = jax.jit(jax.value_and_grad(_hc_loss, argnums=(0, 1), has_aux=True), static_argnums=(2, 3))
      (_, (bin_ref, out_ref)), (gp_ref, gx_ref) = hc_value_and_grad(params, x_sh, False, MODEL_MODE_TRAIN)
      for mode in (MODEL_MODE_TRAIN, MODEL_MODE_PREFILL):
        with self.subTest(model_mode=mode):
          (_, (bin_pal, out_pal)), (gp_pal, gx_pal) = hc_value_and_grad(params, x_sh, True, mode)
          self.assertLess(_rel_l2(bin_pal, bin_ref), 1e-2)
          self.assertLess(_rel_l2(out_pal, out_ref), 1e-2)
          self.assertLess(_rel_l2(gx_pal, gx_ref), 1e-2)
          for g_pal, g_ref in zip(jax.tree.leaves(gp_pal), jax.tree.leaves(gp_ref)):
            self.assertLess(_rel_l2(g_pal, g_ref), 1e-2)

      # Non-bf16 falls back to None.
      self.assertIsNone(hc.fused_pre_post(x_sh.astype(jnp.float32), model_mode=MODEL_MODE_TRAIN, interpret=True))

      # Local tokens not a multiple of IHC_FWD_BLOCK_TOKENS falls back to None.
      x_short = jax.device_put(
          x[:, :16, :, :], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      self.assertIsNone(hc.fused_pre_post(x_short, model_mode=MODEL_MODE_TRAIN, interpret=True))

      # Batch not divisible by b_shards (3 % 2 != 0) falls back to None instead of raising ValueError.
      x_odd_b = jnp.zeros((3, _SEQ_LEN, _STREAMS, _DIM), dtype=jnp.bfloat16)
      self.assertIsNone(hc.fused_pre_post(x_odd_b, model_mode=MODEL_MODE_TRAIN, interpret=True))

    # Disabled flag, emb_dim % 128 != 0, mhc_expansion_rate != 4, and sharded embed axis (TP > 1) fall back to None.
    for fallback_overrides, x_shape in (
        ({"use_mhc_pallas_kernel": False}, (_BATCH, _SEQ_LEN, _STREAMS, _DIM)),
        ({"base_emb_dim": 192}, (_BATCH, _SEQ_LEN, _STREAMS, 192)),
        ({"mhc_expansion_rate": 1}, (_BATCH, _SEQ_LEN, 1, _DIM)),
        (
            {"ici_fsdp_parallelism": 2, "ici_context_parallelism": 1, "ici_tensor_parallelism": 2},
            (_BATCH, _SEQ_LEN, _STREAMS, _DIM),
        ),
    ):
      with self.subTest(fallback_overrides=fallback_overrides):
        cfg_fb = _make_config(**fallback_overrides)
        mesh_fb = maxtext_utils.get_mesh_from_config(cfg_fb)
        with mesh_fb, nn_partitioning.axis_rules(cfg_fb.logical_axis_rules):
          hc_fb = hy4.Hy4HyperConnection(cfg_fb, mesh=mesh_fb, rngs=nnx.Rngs(params=1))
          x_fb = jnp.zeros(x_shape, dtype=jnp.bfloat16)
          self.assertIsNone(hc_fb.fused_pre_post(x_fb, model_mode=MODEL_MODE_TRAIN, interpret=True))

  def test_hy4_decoder_layer_forward_and_grad_parity(self):
    """End-to-end `Hy4DecoderLayer` forward + gradient parity with `use_mhc_pallas_kernel=True` vs `False`."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    layer_overrides = {
        "attention_type": "mla",
        "attention_sink": True,
        "base_mlp_dim": 256,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "head_dim": 64,
        "attention": "dot_product",
        "use_tokamax_splash": False,
        "first_num_dense_layers": 1,
        "num_decoder_layers": 1,
    }
    cfg_ref = _make_config(use_mhc_pallas_kernel=False, **layer_overrides)
    cfg_pal = _make_config(use_mhc_pallas_kernel=True, **layer_overrides)
    mesh = maxtext_utils.get_mesh_from_config(cfg_ref)

    key_x, key_c = jax.random.split(jax.random.PRNGKey(11))
    x_np = np.asarray(jax.random.normal(key_x, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16))
    cot_np = np.asarray(jax.random.normal(key_c, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.float32))
    pos_np = np.broadcast_to(np.arange(_SEQ_LEN, dtype=np.int32)[None, :], (_BATCH, _SEQ_LEN))
    seg_np = np.ones((_BATCH, _SEQ_LEN), dtype=np.int32)

    orig_sharded = ihc_kernels.ihc_pre_and_post_sharded
    fused_calls = []

    def _interpret_sharded(*args, **kwargs):
      fused_calls.append(1)
      kwargs["interpret"] = True
      return orig_sharded(*args, **kwargs)

    def _run_layer(cfg, patch_interpret):
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):

        @nnx.jit
        def _init_layer():
          return hy4.Hy4DecoderLayer(
              config=cfg, model_mode=MODEL_MODE_TRAIN, mesh=mesh, rngs=nnx.Rngs(params=0), layer_idx=0, is_moe=False
          )

        layer = _init_layer()
        graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
        x_sh = jax.device_put(
            x_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
        )
        cot_sh = jax.device_put(
            cot_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
        )
        pos_sh = jax.device_put(pos_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))
        seg_sh = jax.device_put(seg_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))

        def loss_fn(p, x_in):
          m = nnx.merge(graphdef, p, rest)
          y, _, _ = m(
              x_in,
              decoder_segment_ids=seg_sh,
              decoder_positions=pos_sh,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
          return jnp.sum(y.astype(jnp.float32) * cot_sh), y

        ctx = (
            mock.patch.object(ihc_kernels, "ihc_pre_and_post_sharded", side_effect=_interpret_sharded)
            if patch_interpret
            else mock.MagicMock()
        )
        with ctx:
          (_, y), (gp, gx) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(params, x_sh)
      return (
          np.asarray(y, np.float32),
          np.asarray(gx, np.float32),
          [np.asarray(g, np.float32) for g in jax.tree.leaves(gp)],
      )

    y_ref, gx_ref, gp_ref = _run_layer(cfg_ref, patch_interpret=False)
    y_pal, gx_pal, gp_pal = _run_layer(cfg_pal, patch_interpret=True)

    self.assertGreaterEqual(len(fused_calls), 2, "Expected both attn_hc and ffn_hc to dispatch to fused iHC.")
    self.assertLess(_rel_l2(y_pal, y_ref), 2e-2)
    self.assertLess(_rel_l2(gx_pal, gx_ref), 5e-2)
    for g_pal, g_ref in zip(gp_pal, gp_ref):
      self.assertTrue(np.isfinite(g_pal).all())
      if np.linalg.norm(g_ref) > 1e-4:
        self.assertLess(_rel_l2(g_pal, g_ref), 5e-2)

  @pytest.mark.tpu_only
  def test_ihc_pallas_tpu_forward_and_grad_parity(self):
    """Compiles and runs `ihc_pre_and_post_sharded(interpret=False)` fwd + VJP on real TPU hardware."""
    if jax.default_backend() != "tpu":
      self.skipTest("TPU-only test.")
    mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(-1, 1), ("fsdp", "context"))
    batch = max(2, mesh.shape["fsdp"])
    token_pspec = jax.sharding.PartitionSpec("fsdp", "context", None)

    key = jax.random.PRNGKey(21)
    k_x, k_fn, k_sc, k_bs, k_w, k_c = jax.random.split(key, 6)
    x = jax.random.normal(k_x, (batch, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16)
    fn = jax.random.normal(k_fn, (_STREAMS * _DIM, 2 * _STREAMS), jnp.float32) * 0.05
    sc = jnp.array([0.2, 0.2], dtype=jnp.float32) + 0.05 * jax.random.normal(k_sc, (2,), jnp.float32)
    bs = jax.random.normal(k_bs, (2 * _STREAMS,), jnp.float32) * 0.1
    w = jax.random.normal(k_w, (_DIM, _DIM), jnp.float32) * (1.0 / np.sqrt(_DIM))
    cot = jax.random.normal(k_c, (batch, _SEQ_LEN, _STREAMS, _DIM), jnp.float32)

    x_sh = jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None)))
    cot_sh = jax.device_put(
        cot, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
    )
    fn_sh = jax.device_put(fn, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
    sc_sh = jax.device_put(sc, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
    bs_sh = jax.device_put(bs, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
    w_sh = jax.device_put(w, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))

    def ref_loss(x_in, fn_in, sc_in, bs_in, w_in):
      x_f32 = x_in.astype(jnp.float32)
      x_flat = x_f32.reshape(batch, _SEQ_LEN, _STREAMS * _DIM)
      norm = jnp.sqrt(jnp.mean(x_flat * x_flat, axis=-1, keepdims=True) + 1e-6)
      gates = jnp.einsum("bsd,dg->bsg", x_flat / norm, fn_in)
      pre = jax.nn.sigmoid(gates[..., :_STREAMS] * sc_in[0] + bs_in[:_STREAMS])
      post = 2.0 * jax.nn.sigmoid(gates[..., _STREAMS:] * sc_in[1] + bs_in[_STREAMS:])
      b_in = jnp.sum(x_f32 * pre[..., None], axis=2).astype(jnp.bfloat16)
      b_out = jnp.einsum("bsd,de->bse", b_in.astype(jnp.float32), w_in).astype(jnp.bfloat16)
      out = (x_f32 + post[..., None] * b_out.astype(jnp.float32)[:, :, None, :]).astype(jnp.bfloat16)
      return jnp.sum(out.astype(jnp.float32) * cot_sh), out

    def pallas_loss(x_in, fn_in, sc_in, bs_in, w_in):
      b_in, apply_post = ihc_kernels.ihc_pre_and_post_sharded(
          x_in,
          fn_in,
          sc_in,
          bs_in,
          mesh=mesh,
          token_pspec=token_pspec,
          streams=_STREAMS,
          dim=_DIM,
          norm_eps=1e-6,
          eps=1e-6,
          post_magnitude=2.0,
          report_cost_estimate=False,
          interpret=False,
      )
      b_out = jnp.einsum("bsd,de->bse", b_in.astype(jnp.float32), w_in).astype(jnp.bfloat16)
      out = apply_post(b_out)
      return jnp.sum(out.astype(jnp.float32) * cot_sh), out

    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        x_sh, fn_sh, sc_sh, bs_sh, w_sh
    )
    (_, out_pal), grads_pal = jax.jit(jax.value_and_grad(pallas_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        x_sh, fn_sh, sc_sh, bs_sh, w_sh
    )
    self.assertLess(_rel_l2(out_pal, out_ref), 1e-2)
    for name, g_pal, g_ref in zip(("dx", "dfn", "dscale", "dbase", "dw"), grads_pal, grads_ref):
      self.assertLess(_rel_l2(g_pal, g_ref), 1e-2, f"TPU {name} mismatch")

  def test_sharded_entry_validation_and_vmem_cap(self):
    """Checks direct-caller input validation and per-TPU-generation VMEM budget capping."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(use_mhc_pallas_kernel=True)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    token_pspec = jax.sharding.PartitionSpec("fsdp", "context", None)

    x_ok = jnp.zeros((_BATCH, _SEQ_LEN, _STREAMS, _DIM), dtype=jnp.bfloat16)
    fn_ok = jnp.zeros((_STREAMS * _DIM, 2 * _STREAMS), dtype=jnp.float32)
    sc_ok = jnp.ones((2,), dtype=jnp.float32)
    bs_ok = jnp.zeros((2 * _STREAMS,), dtype=jnp.float32)

    common_kwargs = {
        "mesh": mesh,
        "token_pspec": token_pspec,
        "streams": _STREAMS,
        "dim": _DIM,
        "norm_eps": 1e-6,
        "eps": 1e-6,
        "post_magnitude": 2.0,
        "interpret": True,
    }
    # Non-bfloat16 input.
    with self.assertRaisesRegex(ValueError, "requires `bfloat16` inputs"):
      ihc_kernels.ihc_pre_and_post_sharded(x_ok.astype(jnp.float32), fn_ok, sc_ok, bs_ok, **common_kwargs)
    # Local tokens not divisible by IHC_FWD_BLOCK_TOKENS (48 // 2 = 24 % 32 != 0).
    with self.assertRaisesRegex(ValueError, "Local token count"):
      ihc_kernels.ihc_pre_and_post_sharded(
          jnp.zeros((_BATCH, 48, _STREAMS, _DIM), dtype=jnp.bfloat16), fn_ok, sc_ok, bs_ok, **common_kwargs
      )
    # Invalid stream count (2 * streams not divisible by 8).
    with self.assertRaisesRegex(ValueError, "divisible by 8"):
      ihc_kernels.ihc_pre_and_post_sharded(
          jnp.zeros((_BATCH, _SEQ_LEN, 1, _DIM), dtype=jnp.bfloat16),
          jnp.zeros((_DIM, 2), dtype=jnp.float32),
          sc_ok,
          jnp.zeros((2,), dtype=jnp.float32),
          **{**common_kwargs, "streams": 1},
      )
    # dim not divisible by IHC_DIM_CHUNK (192 % 128 != 0).
    with self.assertRaisesRegex(ValueError, "positive multiple of 128"):
      ihc_kernels.ihc_pre_and_post_sharded(
          jnp.zeros((_BATCH, _SEQ_LEN, _STREAMS, 192), dtype=jnp.bfloat16),
          jnp.zeros((_STREAMS * 192, 2 * _STREAMS), dtype=jnp.float32),
          sc_ok,
          bs_ok,
          **{**common_kwargs, "dim": 192},
      )

    # VMEM cap respects smaller TPU generations (v5e 16 MiB, v6e 32 MiB) and caps at 60 MiB on larger ones.
    for hw_mib, expected in (
        (16, int(0.9 * 16 * 1024 * 1024)),
        (32, int(0.9 * 32 * 1024 * 1024)),
        (128, 60 * 1024 * 1024),
    ):
      fake_info = mock.Mock(vmem_capacity_bytes=hw_mib * 1024 * 1024)
      with mock.patch.object(ihc_kernels.pltpu, "get_tpu_info", return_value=fake_info):
        self.assertEqual(ihc_kernels._vmem_limit_bytes(), expected)  # pylint: disable=protected-access


if __name__ == "__main__":
  absltest.main()
