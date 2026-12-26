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

"""Unit and multi-device parity tests for `maxtext.m3.core.kernels`."""

import sys
import types
from unittest import mock
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.m3 import models as m3_models
from maxtext.m3.core import kernels
from maxtext.m3.core.sharding import DefaultSharding, Sharding, TensorType, create_mesh, sharding_from_config
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3Model
from maxtext.m3.models.qwen3_vl import qwen3_vl_flops
from maxtext.utils import maxtext_utils


def _make_test_mesh() -> jax.sharding.Mesh:
  """Builds an `(fsdp, tensor)` mesh sized dynamically from available host devices."""
  n_dev = len(jax.devices())
  tp = 2 if n_dev >= 2 and n_dev % 2 == 0 else 1
  fsdp = n_dev // tp
  return create_mesh(ici={"fsdp": fsdp, "tensor": tp})


def _splash_kernel_for_test(
    sharding: Sharding | None = None,
    *,
    causal: bool = True,
    sliding_window: int | None = None,
    attn_logits_soft_cap: float | None = None,
    gqa_head_stacking: bool = False,
    q_layout: str = "HEAD_DIM_MINOR",
    k_layout: str = "HEAD_DIM_MINOR",
    v_layout: str = "HEAD_DIM_MINOR",
    max_logit_const: float | None = None,
    use_base2_exp: bool = False,
) -> kernels.AttentionKernel:
  s = sharding or DefaultSharding()
  q_spec = s("attention_kernel_q", ("batch", "heads", "length", "head_dim"), TensorType.ACTIVATION)
  kv_spec = s("attention_kernel_kv", ("batch", "kv_heads", "kv_length", "head_dim"), TensorType.ACTIVATION)
  splash_cfg = kernels.SplashConfig(
      block_q=128,
      block_kv=128,
      block_kv_compute=128,
      block_q_dkv=128,
      block_kv_dkv=128,
      block_kv_dkv_compute=128,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      use_base2_exp=use_base2_exp,
      max_logit_const=max_logit_const,
  )
  return kernels.AttentionKernel(
      backend="splash",
      batch=q_spec[0],
      heads=q_spec[1],
      kv_heads=kv_spec[1],
      length=q_spec[2],
      kv_length=kv_spec[2],
      causal=causal,
      sliding_window=sliding_window,
      attn_logits_soft_cap=attn_logits_soft_cap,
      float32_logits=True,
      gqa_head_stacking=gqa_head_stacking,
      splash=splash_cfg,
  )


class TestSplashVsXlaParity:
  """Forward and backward leaf-gradient parity between `xla` and `splash` backends."""

  def test_build_single_head_mask_swa_is_computable_mask(self):
    # pylint: disable=protected-access
    _, mtk_mask, _ = kernels._import_splash()
    mask_causal = kernels._build_single_head_mask(
        128, 128, causal=True, sliding_window=64, gqa_head_stacking=False, q_seq_shards=1
    )
    mask_noncausal = kernels._build_single_head_mask(
        128, 128, causal=False, sliding_window=64, gqa_head_stacking=False, q_seq_shards=1
    )
    assert isinstance(mask_causal, mtk_mask._ComputableMask)
    assert isinstance(mask_noncausal, mtk_mask._ComputableMask)

  def test_causal_gqa_seq_minor_and_max_logit_fwd_bwd_parity(self):
    mesh = _make_test_mesh()
    batch = max(4, len(jax.devices()))
    seq_len, n_q, n_kv, head_dim = 256, 8, 2, 64
    rng = jax.random.key(11)
    kq, kk, kv, kc = jax.random.split(rng, 4)
    q = jax.random.normal(kq, (batch, seq_len, n_q, head_dim), dtype=jnp.float32) * (head_dim**-0.5)
    k = jax.random.normal(kk, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    v = jax.random.normal(kv, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    cotangent = jax.random.normal(kc, (batch, seq_len, n_q, head_dim), dtype=jnp.float32)

    xla_kern = kernels.AttentionKernel(backend="xla", causal=True, float32_logits=True)
    splash_const_kern = _splash_kernel_for_test(
        causal=True,
        q_layout="SEQ_MINOR",
        k_layout="SEQ_MINOR",
        v_layout="SEQ_MINOR",
        max_logit_const=25.0,
        use_base2_exp=False,
    )
    splash_dyn_kern = _splash_kernel_for_test(
        causal=True,
        q_layout="SEQ_MINOR",
        k_layout="SEQ_MINOR",
        v_layout="SEQ_MINOR",
        use_base2_exp=False,
    )
    dyn_max_logit = jnp.full((n_q,), 25.0, dtype=jnp.float32)

    with jax.set_mesh(mesh):
      with pytest.raises(ValueError, match="max_logit"):
        splash_const_kern(q, k, v, max_logit_value=25.0)

      def loss_xla(q_in, k_in, v_in):
        out = xla_kern(q_in, k_in, v_in)
        return jnp.sum(out * cotangent), out

      def loss_splash_const(q_in, k_in, v_in):
        out = splash_const_kern(q_in, k_in, v_in)
        return jnp.sum(out * cotangent), out

      def loss_splash_dyn(q_in, k_in, v_in, mlv):
        out = splash_dyn_kern(q_in, k_in, v_in, max_logit_value=mlv)
        return jnp.sum(out * cotangent), out

      (_, out_xla), grads_xla = jax.jit(jax.value_and_grad(loss_xla, argnums=(0, 1, 2), has_aux=True))(q, k, v)
      (_, out_const), grads_const = jax.jit(jax.value_and_grad(loss_splash_const, argnums=(0, 1, 2), has_aux=True))(
          q, k, v
      )
      (_, out_dyn), grads_dyn = jax.jit(jax.value_and_grad(loss_splash_dyn, argnums=(0, 1, 2), has_aux=True))(
          q, k, v, dyn_max_logit
      )

    for out_sp, grads_sp in ((out_const, grads_const), (out_dyn, grads_dyn)):
      np.testing.assert_allclose(np.asarray(out_sp), np.asarray(out_xla), rtol=1e-4, atol=1e-4)
      for g_sp, g_xl in zip(grads_sp, grads_xla):
        np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_xl), rtol=2e-4, atol=2e-4)

  def test_sliding_window_and_negative_control(self):
    mesh = _make_test_mesh()
    batch = max(4, len(jax.devices()))
    seq_len, window, n_q, n_kv, head_dim = 256, 128, 4, 2, 128
    rng = jax.random.key(23)
    kq, kk, kv, kc = jax.random.split(rng, 4)
    q = jax.random.normal(kq, (batch, seq_len, n_q, head_dim), dtype=jnp.float32) * (head_dim**-0.5)
    k = jax.random.normal(kk, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    v = jax.random.normal(kv, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    cotangent = jax.random.normal(kc, (batch, seq_len, n_q, head_dim), dtype=jnp.float32)

    xla_swa = kernels.AttentionKernel(backend="xla", causal=True, sliding_window=window, float32_logits=True)
    splash_swa = _splash_kernel_for_test(causal=True, sliding_window=window, use_base2_exp=False)
    splash_global = _splash_kernel_for_test(causal=True, sliding_window=None, use_base2_exp=False)

    with jax.set_mesh(mesh):
      (_, out_xla), grads_xla = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi: (jnp.sum(xla_swa(qi, ki, vi) * cotangent), xla_swa(qi, ki, vi)),
              argnums=(0, 1, 2),
              has_aux=True,
          )
      )(q, k, v)
      (_, out_splash), grads_splash = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi: (jnp.sum(splash_swa(qi, ki, vi) * cotangent), splash_swa(qi, ki, vi)),
              argnums=(0, 1, 2),
              has_aux=True,
          )
      )(q, k, v)

      # Negative control: perturb early keys (index 0..15) and inspect tail queries (index 200..255),
      # which lie strictly outside the 128-token causal sliding window.
      k_perturbed = k.at[:, :16, :, :].add(5.0)
      out_swa_pert = jax.jit(splash_swa)(q, k_perturbed, v)
      out_global_base = jax.jit(splash_global)(q, k, v)
      out_global_pert = jax.jit(splash_global)(q, k_perturbed, v)

    np.testing.assert_allclose(np.asarray(out_splash), np.asarray(out_xla), rtol=1e-4, atol=1e-4)
    for g_sp, g_xl in zip(grads_splash, grads_xla):
      np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_xl), rtol=2e-4, atol=2e-4)

    np.testing.assert_allclose(np.asarray(out_swa_pert[:, 200:]), np.asarray(out_splash[:, 200:]), rtol=0.0, atol=1e-6)
    global_tail_diff = float(np.max(np.abs(np.asarray(out_global_pert[:, 200:]) - np.asarray(out_global_base[:, 200:]))))
    assert global_tail_diff > 1e-2, f"Expected global attention negative control to fire, got {global_tail_diff}"

  def test_gqa_head_stacking_packed_segments_and_padding_isolation(self):
    mesh = _make_test_mesh()
    batch = max(4, len(jax.devices()))
    seq_len, n_q, n_kv, head_dim = 256, 8, 2, 64
    rng = jax.random.key(37)
    kq, kk, kv, kc = jax.random.split(rng, 4)
    q = jax.random.normal(kq, (batch, seq_len, n_q, head_dim), dtype=jnp.float32) * (head_dim**-0.5)
    k = jax.random.normal(kk, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    v = jax.random.normal(kv, (batch, seq_len, n_kv, head_dim), dtype=jnp.float32)
    cotangent = jax.random.normal(kc, (batch, seq_len, n_q, head_dim), dtype=jnp.float32)

    seg_row = jnp.concatenate(
        [
            jnp.ones((96,), dtype=jnp.int32),
            jnp.full((112,), 2, dtype=jnp.int32),
            jnp.zeros((48,), dtype=jnp.int32),
        ]
    )
    segment_ids = jnp.broadcast_to(seg_row[None, :], (batch, seq_len))

    xla_kern = kernels.AttentionKernel(backend="xla", causal=True, sliding_window=128, float32_logits=True)
    stacked_splash = _splash_kernel_for_test(
        causal=True,
        sliding_window=128,
        gqa_head_stacking=True,
        q_layout="SEQ_MINOR",
        k_layout="SEQ_MINOR",
        v_layout="SEQ_MINOR",
        use_base2_exp=False,
    )

    with jax.set_mesh(mesh):
      (_, out_xla), grads_xla = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi: (
                  jnp.sum(xla_kern(qi, ki, vi, segment_ids=segment_ids) * cotangent),
                  xla_kern(qi, ki, vi, segment_ids=segment_ids),
              ),
              argnums=(0, 1, 2),
              has_aux=True,
          )
      )(q, k, v)
      (_, out_stacked), grads_stacked = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi: (
                  jnp.sum(stacked_splash(qi, ki, vi, segment_ids=segment_ids) * cotangent),
                  stacked_splash(qi, ki, vi, segment_ids=segment_ids),
              ),
              argnums=(0, 1, 2),
              has_aux=True,
          )
      )(q, k, v)

      # Negative control: perturbing segment-1 keys must not alter segment-2 outputs when segment_ids is passed,
      # whereas omitting segment_ids changes segment-2 outputs inside the 128-token window.
      k_seg1_pert = k.at[:, 64:96, :, :].add(4.0)
      out_seg_pert = jax.jit(lambda qi, ki, vi: stacked_splash(qi, ki, vi, segment_ids=segment_ids))(q, k_seg1_pert, v)
      out_unseg_base = jax.jit(stacked_splash)(q, k, v)
      out_unseg_pert = jax.jit(stacked_splash)(q, k_seg1_pert, v)

    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads_stacked)
    np.testing.assert_allclose(np.asarray(out_stacked), np.asarray(out_xla), rtol=1e-4, atol=1e-4)
    for g_sp, g_xl in zip(grads_stacked, grads_xla):
      np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_xl), rtol=2e-4, atol=2e-4)

    # Padded positions (segment_ids == 0) must produce exact zeros in output and dQ.
    np.testing.assert_array_equal(np.asarray(out_stacked[:, 208:]), 0.0)
    np.testing.assert_array_equal(np.asarray(grads_stacked[0][:, 208:]), 0.0)

    # Segment boundary isolation + firing negative control.
    np.testing.assert_allclose(np.asarray(out_seg_pert[:, 96:208]), np.asarray(out_stacked[:, 96:208]), atol=1e-6)
    unseg_diff = float(np.max(np.abs(np.asarray(out_unseg_pert[:, 96:140]) - np.asarray(out_unseg_base[:, 96:140]))))
    assert unseg_diff > 1e-2, f"Expected unsegmented negative control to fire, got {unseg_diff}"

  def test_soft_cap_sinks_and_asymmetric_value_head_dim(self):
    mesh = _make_test_mesh()
    batch = max(4, len(jax.devices()))
    seq_len, n_q, n_kv, d_qk, d_v = 128, 4, 2, 128, 64
    rng = jax.random.key(53)
    kq, kk, kv, ks, kc = jax.random.split(rng, 5)
    q = jax.random.normal(kq, (batch, seq_len, n_q, d_qk), dtype=jnp.float32) * 0.2
    k = jax.random.normal(kk, (batch, seq_len, n_kv, d_qk), dtype=jnp.float32)
    v = jax.random.normal(kv, (batch, seq_len, n_kv, d_v), dtype=jnp.float32)
    sinks = jax.random.normal(ks, (n_q,), dtype=jnp.float32)
    cotangent = jax.random.normal(kc, (batch, seq_len, n_q, d_v), dtype=jnp.float32)

    xla_kern = kernels.AttentionKernel(backend="xla", causal=True, attn_logits_soft_cap=30.0, float32_logits=True)
    splash_kern = _splash_kernel_for_test(causal=True, attn_logits_soft_cap=30.0, use_base2_exp=False)

    with jax.set_mesh(mesh):
      (_, out_xla), grads_xla = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi, si: (
                  jnp.sum(xla_kern(qi, ki, vi, sinks=si) * cotangent),
                  xla_kern(qi, ki, vi, sinks=si),
              ),
              argnums=(0, 1, 2, 3),
              has_aux=True,
          )
      )(q, k, v, sinks)
      (_, out_splash), grads_splash = jax.jit(
          jax.value_and_grad(
              lambda qi, ki, vi, si: (
                  jnp.sum(splash_kern(qi, ki, vi, sinks=si) * cotangent),
                  splash_kern(qi, ki, vi, sinks=si),
              ),
              argnums=(0, 1, 2, 3),
              has_aux=True,
          )
      )(q, k, v, sinks)

    assert out_splash.shape == (batch, seq_len, n_q, d_v)
    np.testing.assert_allclose(np.asarray(out_splash), np.asarray(out_xla), rtol=2e-4, atol=2e-4)
    for g_sp, g_xl in zip(grads_splash, grads_xla):
      np.testing.assert_allclose(np.asarray(g_sp), np.asarray(g_xl), rtol=3e-4, atol=3e-4)

  def test_splash_sinks_grad_dtype_with_bf16_activations(self):
    """bf16 activations with float32 `sinks` give a float32 `sinks` gradient, also with a second consumer."""
    mesh = _make_test_mesh()
    batch = max(4, len(jax.devices()))
    seq_len, n_q, n_kv, head_dim = 128, 4, 2, 128
    kq, kk, kv, ks = jax.random.split(jax.random.key(59), 4)
    q = jax.random.normal(kq, (batch, seq_len, n_q, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(kk, (batch, seq_len, n_kv, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(kv, (batch, seq_len, n_kv, head_dim), dtype=jnp.bfloat16)
    sinks = jax.random.normal(ks, (n_q,), dtype=jnp.float32)
    splash_kern = _splash_kernel_for_test(causal=True)

    def loss(si):
      """Uses `sinks` in the kernel and in a second term, so the two cotangents must be summed."""
      return jnp.sum(splash_kern(q, k, v, sinks=si).astype(jnp.float32)) + jnp.sum(si**2)

    with jax.set_mesh(mesh):
      dsinks = jax.jit(jax.grad(loss))(sinks)
    assert dsinks.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(dsinks)))


class TestLiveQwen3AdoptionAndScan:
  """Verifies live `Qwen3Model` adoption under `ShardMode.AUTO` + `ScannedLayers` + `MODEL_FLOPS_REGISTRY`."""

  def test_qwen3_scanned_auto_mesh_xla_vs_splash_param_grad_parity(self):
    mesh = _make_test_mesh()
    base_kwargs = {
        "run_name": "qwen3_kernels_test",
        "model_name": "qwen3-0.6b",
        "override_model_config": True,
        "use_m3_model": True,
        "base_emb_dim": 128,
        "base_num_query_heads": 8,
        "base_num_kv_heads": 2,
        "head_dim": 64,
        "base_mlp_dim": 256,
        "base_num_decoder_layers": 2,
        "vocab_size": 256,
        "max_target_length": 128,
        "per_device_batch_size": 1.0,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "float32_logits": True,
        "sa_use_base2_exp": False,
        "scan_layers": True,
        "enable_checkpointing": False,
        "skip_jax_distributed_system": True,
    }
    cfg_xla = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], attention="dot_product", **base_kwargs)
    cfg_splash = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        attention="flash",
        sa_gqa_head_stacking=True,
        sa_q_layout="SEQ_MINOR",
        sa_k_layout="SEQ_MINOR",
        sa_v_layout="SEQ_MINOR",
        **base_kwargs,
    )

    batch_size = max(4, len(jax.devices()))
    tokens = jax.random.randint(jax.random.key(0), (batch_size, 128), 0, 256, dtype=jnp.int32)
    cotangent = jax.random.normal(jax.random.key(1), (batch_size, 128, 256), dtype=jnp.float32)

    with jax.set_mesh(mesh):
      model_xla = m3_scan.maybe_apply_scan(Qwen3Model(cfg_xla, mesh=mesh, rngs=nnx.Rngs(7)), cfg_xla)
      model_splash = m3_scan.maybe_apply_scan(Qwen3Model(cfg_splash, mesh=mesh, rngs=nnx.Rngs(7)), cfg_splash)
      assert model_xla.mesh is mesh and model_splash.mesh is mesh
      assert m3_models.create_model(cfg_xla, mesh=mesh, rngs=nnx.Rngs(7)).mesh is mesh

      paths_xla = [p for p, _ in jax.tree_util.tree_leaves_with_path(nnx.state(model_xla, nnx.Param))]
      paths_splash = [p for p, _ in jax.tree_util.tree_leaves_with_path(nnx.state(model_splash, nnx.Param))]
      assert paths_xla == paths_splash

      @nnx.jit
      def step_grad(m, tok, cot):
        def loss_fn(mod):
          logits = mod(tok)
          return jnp.sum(logits.astype(jnp.float32) * cot), logits

        (_, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return logits, nnx.state(grads, nnx.Param)

      logits_xla, grads_xla = step_grad(model_xla, tokens, cotangent)
      logits_splash, grads_splash = step_grad(model_splash, tokens, cotangent)

    np.testing.assert_allclose(np.asarray(logits_splash), np.asarray(logits_xla), rtol=2e-4, atol=2e-4)
    for (path, g_sp), (_, g_xl) in zip(
        jax.tree_util.tree_leaves_with_path(grads_splash),
        jax.tree_util.tree_leaves_with_path(grads_xla),
    ):
      np.testing.assert_allclose(
          np.asarray(g_sp[...]),
          np.asarray(g_xl[...]),
          rtol=5e-4,
          atol=5e-4,
          err_msg=f"Gradient mismatch at leaf {path}",
      )

  def test_qwen3_explicit_mesh_sequence_parallel_xla_vs_splash_grad_parity(self):
    n_dev = len(jax.devices())
    ici = {"fsdp": max(1, n_dev // 2), "tensor": 2} if n_dev >= 2 else {}
    mesh_exp = create_mesh(ici=ici, explicit=True)
    mesh_auto = create_mesh(ici=ici, explicit=False)
    assert kernels.resolve_mesh_axes(mesh_exp, ("data", "fsdp")) == ("fsdp" if n_dev >= 4 else None)
    assert kernels.resolve_mesh_axes(mesh_auto, ("data", "fsdp")) == ("data", "fsdp")

    base_kwargs = {
        "run_name": "qwen3_explicit_sp_test",
        "model_name": "qwen3-0.6b",
        "override_model_config": True,
        "use_m3_model": True,
        "shard_mode": "explicit",
        "ici_tensor_sequence_parallelism": 2 if n_dev >= 2 else 1,
        "ici_tensor_parallelism": 1,
        "ici_fsdp_parallelism": max(1, n_dev // 2) if n_dev >= 4 else 1,
        "base_emb_dim": 128,
        "base_num_query_heads": 8,
        "base_num_kv_heads": 2,
        "head_dim": 64,
        "base_mlp_dim": 256,
        "base_num_decoder_layers": 2,
        "vocab_size": 256,
        "max_target_length": 128,
        "per_device_batch_size": 1.0,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "float32_logits": True,
        "sa_use_base2_exp": False,
        "scan_layers": True,
        "enable_checkpointing": False,
        "skip_jax_distributed_system": True,
    }
    cfg_xla = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], attention="dot_product", **base_kwargs)
    cfg_splash = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        attention="flash",
        sa_gqa_head_stacking=True,
        sa_q_layout="SEQ_MINOR",
        sa_k_layout="SEQ_MINOR",
        sa_v_layout="SEQ_MINOR",
        **base_kwargs,
    )

    batch_size = max(4, n_dev)
    tokens_raw = jax.random.randint(jax.random.key(11), (batch_size, 128), 0, 256, dtype=jnp.int32)
    positions_raw = jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (batch_size, 128))
    seg_raw = jnp.concatenate(
        [jnp.ones((batch_size, 96), dtype=jnp.int32), jnp.zeros((batch_size, 32), dtype=jnp.int32)],
        axis=1,
    )
    cotangent_raw = jax.random.normal(jax.random.key(12), (batch_size, 128, 256), dtype=jnp.float32)

    with jax.set_mesh(mesh_exp):
      sharding = sharding_from_config(cfg_xla)
      tokens = sharding.constrain(tokens_raw, "tokens", ("batch", "length"))
      positions = sharding.constrain(positions_raw, "positions", ("batch", "length"))
      seg = sharding.constrain(seg_raw, "segment_ids", ("batch", "length"))
      cotangent = sharding.constrain(cotangent_raw, "cotangent", ("batch", "length", "vocab"))

      model_xla = m3_scan.maybe_apply_scan(Qwen3Model(cfg_xla, mesh=mesh_exp, rngs=nnx.Rngs(7)), cfg_xla)
      model_splash = m3_scan.maybe_apply_scan(Qwen3Model(cfg_splash, mesh=mesh_exp, rngs=nnx.Rngs(7)), cfg_splash)

      @nnx.jit
      def step_grad(m, tok, pos, s_ids, cot):
        def loss_fn(mod):
          logits = mod(tok, pos, decoder_segment_ids=s_ids)
          return jnp.sum(logits.astype(jnp.float32) * cot), logits

        (_, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return logits, nnx.state(grads, nnx.Param)

      logits_xla, grads_xla = step_grad(model_xla, tokens, positions, seg, cotangent)
      logits_splash, grads_splash = step_grad(model_splash, tokens, positions, seg, cotangent)

      # Negative control: perturbing padding tokens (index 96..127 where seg==0) must not alter active token logits (0..95).
      tokens_pert = sharding.constrain(tokens_raw.at[:, 96:].set(123), "tokens_pert", ("batch", "length"))
      logits_splash_pert, _ = step_grad(model_splash, tokens_pert, positions, seg, cotangent)
      logits_unmasked_base, _ = step_grad(
          model_splash,
          tokens,
          positions,
          sharding.constrain(jnp.ones_like(seg_raw), "seg_all", ("batch", "length")),
          cotangent,
      )
      logits_unmasked_pert, _ = step_grad(
          model_splash,
          tokens_pert,
          positions,
          sharding.constrain(jnp.ones_like(seg_raw), "seg_all", ("batch", "length")),
          cotangent,
      )

    np.testing.assert_allclose(np.asarray(logits_splash[:, :96]), np.asarray(logits_xla[:, :96]), rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(
        np.asarray(logits_splash_pert[:, :96]), np.asarray(logits_splash[:, :96]), rtol=0.0, atol=1e-6
    )
    unmasked_tail_diff = float(
        np.max(np.abs(np.asarray(logits_unmasked_pert[:, 96:]) - np.asarray(logits_unmasked_base[:, 96:])))
    )
    assert unmasked_tail_diff > 1e-2, f"Expected unmasked negative control to fire, got {unmasked_tail_diff}"
    for (path, g_sp), (_, g_xl) in zip(
        jax.tree_util.tree_leaves_with_path(grads_splash),
        jax.tree_util.tree_leaves_with_path(grads_xla),
    ):
      np.testing.assert_allclose(
          np.asarray(g_sp[...]),
          np.asarray(g_xl[...]),
          rtol=5e-4,
          atol=5e-4,
          err_msg=f"Explicit SP gradient mismatch at leaf {path}",
      )

  @pytest.mark.parametrize("model_name", ["qwen3-0.6b", "qwen3-vl-2b"])
  def test_qwen3_flops_registry_matches_legacy(self, model_name: str):
    assert model_name in m3_models.MODEL_FLOPS_REGISTRY
    common_kw = {
        "run_name": "flops_parity",
        "model_name": model_name,
        "per_device_batch_size": 1.0,
        "max_target_length": 512,
        "scan_layers": False,
        "enable_checkpointing": False,
        "skip_jax_distributed_system": True,
    }
    text_kw = {**common_kw, "override_model_config": True, "use_multimodal": False}
    cfg_m3_text = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], use_m3_model=True, **text_kw)
    cfg_legacy_text = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], use_m3_model=False, **text_kw)
    m3_text_flops = maxtext_utils.calculate_tflops_training_per_device(cfg_m3_text, log=False)
    legacy_text_flops = maxtext_utils.calculate_tflops_training_per_device(cfg_legacy_text, log=False)
    np.testing.assert_allclose(m3_text_flops, legacy_text_flops, rtol=1e-12, atol=1e-12)

    if model_name == "qwen3-vl-2b":
      cfg_m3_mm = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], use_m3_model=True, **common_kw)
      cfg_legacy_mm = pyconfig.initialize(["", "src/maxtext/configs/base.yml"], use_m3_model=False, **common_kw)
      m3_mm_flops = maxtext_utils.calculate_tflops_training_per_device(cfg_m3_mm, log=False)
      legacy_mm_flops = maxtext_utils.calculate_tflops_training_per_device(cfg_legacy_mm, log=False)
      enc_w_fwd, merger_w_fwd, vis_a_fwd = qwen3_vl_flops.calculate_qwen3_vl_vision_components_fwd_flops(cfg_m3_mm)
      expected_mm_flops = (
          legacy_mm_flops[0] + (enc_w_fwd + 3.0 * merger_w_fwd + vis_a_fwd) / 1e12,
          legacy_mm_flops[1] + (3.0 * merger_w_fwd) / 1e12,
          legacy_mm_flops[2] + vis_a_fwd / 1e12,
      )
      np.testing.assert_allclose(m3_mm_flops, expected_mm_flops, rtol=1e-12, atol=1e-12)


class TestFailClosedValidation:
  """Ensures unsupported Splash configurations fail closed rather than silently falling back to XLA."""

  def test_short_or_unaligned_sequence_raises_on_splash(self):
    bad_cfg = types.SimpleNamespace(
        attention="flash",
        attention_type="global",
        max_target_length=96,
    )
    with pytest.raises(ValueError, match="multiple of 128"):
      kernels.validate_attention_config(bad_cfg)

    mesh = _make_test_mesh()
    splash_kern = _splash_kernel_for_test()
    q = jnp.ones((4, 64, 4, 64), dtype=jnp.float32)
    k = jnp.ones((4, 64, 2, 64), dtype=jnp.float32)
    with jax.set_mesh(mesh):
      with pytest.raises(ValueError, match="multiple of 128"):
        splash_kern(q, k, k)

  def test_invalid_layout_and_invalid_gqa_stacking_raise(self):
    with pytest.raises(ValueError, match="sa_q_layout"):
      kernels.validate_attention_config(
          types.SimpleNamespace(attention="flash", attention_type="global", max_target_length=256, sa_q_layout="BAD")
      )
    with pytest.raises(ValueError, match="head_dim == 64"):
      kernels.validate_attention_config(
          types.SimpleNamespace(
              attention="flash",
              attention_type="global",
              max_target_length=256,
              sa_gqa_head_stacking=True,
              head_dim=128,
              num_query_heads=8,
              num_kv_heads=2,
          )
      )
    with pytest.raises(ValueError, match="even GQA group size"):
      kernels.validate_attention_config(
          types.SimpleNamespace(
              attention="flash",
              attention_type="global",
              max_target_length=256,
              sa_gqa_head_stacking=True,
              head_dim=64,
              num_query_heads=6,
              num_kv_heads=2,
          )
      )

  def test_sharded_kv_sequence_and_missing_mesh_raise(self):
    splash_kern = _splash_kernel_for_test()
    q = jnp.ones((4, 128, 4, 64), dtype=jnp.float32)
    k = jnp.ones((4, 128, 2, 64), dtype=jnp.float32)
    with pytest.raises(ValueError, match="active mesh"):
      splash_kern(q, k, k)

    n_dev = len(jax.devices())
    if n_dev >= 2:
      mesh = create_mesh(ici={"fsdp": n_dev // 2, "tensor": 2})
      ring_kern = kernels.AttentionKernel(
          backend="splash",
          batch="fsdp",
          heads=None,
          kv_heads=None,
          length="tensor",
          kv_length="tensor",
      )
      with jax.set_mesh(mesh):
        with pytest.raises(NotImplementedError, match="ring attention"):
          ring_kern(q, k, k)

  def test_xla_validates_max_logit_value_and_preserves_bf16_fast_path(self):
    q = jnp.ones((2, 128, 4, 64), dtype=jnp.bfloat16)
    k = jnp.ones((2, 128, 2, 64), dtype=jnp.bfloat16)
    v = jnp.ones((2, 128, 2, 64), dtype=jnp.bfloat16)

    with pytest.raises(ValueError, match="max_logit_value must be > 0"):
      kernels.dot_product_attention(q, k, v, kernel=kernels.XLA_ATTENTION, max_logit_value=-1.0)
    with pytest.raises(ValueError, match="scalar or have shape"):
      kernels.dot_product_attention(
          q, k, v, kernel=kernels.XLA_ATTENTION, max_logit_value=jnp.ones((2, 4), dtype=jnp.float32)
      )
    kern_const = kernels.AttentionKernel(backend="xla", splash=kernels.SplashConfig(max_logit_const=30.0))
    with pytest.raises(ValueError, match="max_logit_const"):
      kern_const(q, k, v, max_logit_value=20.0)

    hlo_xla = jax.jit(kernels.XLA_ATTENTION).lower(q, k, v).compile().as_text()
    assert "f32[2,128,4,64]" not in hlo_xla
    assert "pred[2,1,128,128]" not in hlo_xla

    # Positive control 1: explicit .astype(jnp.float32) compiled HLO DOES contain f32[2,128,4,64].
    def fn_f32(qi, ki, vi):
      return kernels.dot_product_attention(
          qi.astype(jnp.float32), ki.astype(jnp.float32), vi.astype(jnp.float32), kernel=kernels.XLA_ATTENTION
      )

    hlo_f32 = jax.jit(fn_f32).lower(q, k, v).compile().as_text()
    assert "f32[2,128,4,64]" in hlo_f32

    cfg = types.SimpleNamespace(
        emb_dim=128,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        matmul_precision="default",
        normalization_layer_epsilon=1e-6,
        use_qk_norm=True,
        rope_max_timescale=10000.0,
        attention="dot_product",
        attention_type="global",
        float32_logits=True,
    )
    attn = Qwen3Attention(config=cfg, mesh=create_mesh(devices=jax.devices()[:1]), rngs=nnx.Rngs(params=0))
    x = jnp.ones((2, 128, 128), dtype=jnp.bfloat16)
    hlo_qwen = (
        nnx.jit(lambda m, inp: m(inp, decoder_positions=None, decoder_segment_ids=None))
        .lower(attn, x)
        .compile()
        .as_text()
    )
    assert "pred[2,128,128]" not in hlo_qwen
    assert "pred[2,1,128,128]" not in hlo_qwen

    # Unpacked training (`train.py` / `m3/train/loop.py`) passes explicit `(B, S)` `decoder_positions` with
    # `decoder_segment_ids=None` and must also stay on the `is_causal=True` fast path without 3D/4D masks.
    pos_unpacked = jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (2, 128))
    hlo_unpacked_pos = (
        nnx.jit(lambda m, inp, p: m(inp, decoder_positions=p, decoder_segment_ids=None))
        .lower(attn, x, pos_unpacked)
        .compile()
        .as_text()
    )
    assert "pred[2,128,128]" not in hlo_unpacked_pos
    assert "pred[2,1,128,128]" not in hlo_unpacked_pos

    # Positive control 2: packed `decoder_segment_ids` compiled HLO DOES materialize pred[2,128,128].
    seg_packed = jnp.ones((2, 128), dtype=jnp.int32)
    hlo_packed = (
        nnx.jit(lambda m, inp, p, s: m(inp, decoder_positions=p, decoder_segment_ids=s))
        .lower(attn, x, pos_unpacked, seg_packed)
        .compile()
        .as_text()
    )
    assert "pred[2,128,128]" in hlo_packed or "pred[2,1,128,128]" in hlo_packed

  def test_xla_float32_logits_false_preserves_bf16_logits_and_softmax(self):
    kern_bf16 = kernels.AttentionKernel(backend="xla", float32_logits=False)
    q = jax.random.normal(jax.random.PRNGKey(0), (2, 16, 4, 32), dtype=jnp.bfloat16)
    k = jax.random.normal(jax.random.PRNGKey(1), (2, 16, 2, 32), dtype=jnp.bfloat16)
    v = jax.random.normal(jax.random.PRNGKey(2), (2, 16, 2, 32), dtype=jnp.bfloat16)

    jaxpr_bf16 = str(jax.make_jaxpr(kern_bf16)(q, k, v))
    jaxpr_xla = str(jax.make_jaxpr(kernels.XLA_ATTENTION)(q, k, v))
    assert "BF16_BF16_F32" not in jaxpr_bf16
    assert "BF16_BF16_F32" in jaxpr_xla

    out = kern_bf16(q, k, v)

    batch, q_len, num_q_heads, head_dim_qk = q.shape
    kv_len = k.shape[1]
    num_kv_heads = k.shape[2]
    head_dim_v = v.shape[3]
    groups = num_q_heads // num_kv_heads
    q_g = jnp.reshape(q, (batch, q_len, num_kv_heads, groups, head_dim_qk))
    scores = jnp.einsum("btkgd,bskd->bkgts", q_g, k)
    mask = jnp.arange(kv_len)[None, :] <= jnp.arange(q_len)[:, None]
    scores = jnp.where(mask[None, None, None, :, :], scores, -1e10)
    logits = jnp.reshape(scores, (batch, num_q_heads, q_len, kv_len))
    local_max = jnp.max(logits, axis=-1, keepdims=True)
    local_exp = jnp.exp(logits - local_max)
    local_sum = jnp.sum(local_exp, axis=-1, keepdims=True)
    local_exp_grouped = jnp.reshape(local_exp.astype(v.dtype), (batch, num_kv_heads, groups, q_len, kv_len))
    out_einsum = jnp.einsum("bkgts,bskd->btkgd", local_exp_grouped, v)
    out_einsum = jnp.reshape(out_einsum, (batch, q_len, num_q_heads, head_dim_v))
    denom = jnp.transpose(jnp.where(local_sum > 0, local_sum, 1.0), (0, 2, 1, 3))
    ref_bf16 = (out_einsum / denom).astype(v.dtype)

    assert jnp.max(jnp.abs(out - ref_bf16)) == 0.0

    cfg = types.SimpleNamespace(
        emb_dim=128,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        matmul_precision="default",
        normalization_layer_epsilon=1e-6,
        use_qk_norm=True,
        rope_max_timescale=10000.0,
        attention="dot_product",
        attention_type="global",
        float32_logits=False,
    )
    attn = Qwen3Attention(config=cfg, mesh=create_mesh(devices=jax.devices()[:1]), rngs=nnx.Rngs(params=0))
    x = jnp.ones((2, 16, 128), dtype=jnp.bfloat16)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :], (2, 16))
    graphdef, state = nnx.split(attn)

    def _call_qwen(s, inp, p):
      m = nnx.merge(graphdef, s)
      return m(inp, decoder_positions=p, decoder_segment_ids=None)

    jaxpr_qwen = str(jax.make_jaxpr(_call_qwen)(state, x, pos))
    assert "BF16_BF16_F32" not in jaxpr_qwen


def test_splash_explicit_context_parallel_forward_and_grad_parity():
  """Verifies Splash under AxisType.Explicit with context > 1 reshards MaskInfo leaves and matches XLA."""
  devices = jax.devices()
  if len(devices) < 4:
    pytest.skip(f"Requires >= 4 devices; got {len(devices)}.")

  batch, seq_len, num_q_heads, num_kv_heads, head_dim = 2, 512, 4, 2, 128
  key_q, key_k, key_v, key_cot = jax.random.split(jax.random.key(42), 4)
  q_np = jax.random.normal(key_q, (batch, seq_len, num_q_heads, head_dim), dtype=jnp.float32) * 0.2
  k_np = jax.random.normal(key_k, (batch, seq_len, num_kv_heads, head_dim), dtype=jnp.float32) * 0.2
  v_np = jax.random.normal(key_v, (batch, seq_len, num_kv_heads, head_dim), dtype=jnp.float32) * 0.2
  cot_np = jax.random.normal(key_cot, (batch, seq_len, num_q_heads, head_dim), dtype=jnp.float32)
  pos_1d = jnp.arange(seq_len, dtype=jnp.int32)
  seg_row0 = jnp.where(pos_1d < 96, 1, jnp.where(pos_1d < 208, 2, 0)).astype(jnp.int32)
  seg_row1 = jnp.where(pos_1d < 144, 1, 0).astype(jnp.int32)
  seg_np = jnp.stack([seg_row0, seg_row1], axis=0)

  mesh_1 = create_mesh(devices=devices[:1])
  with jax.set_mesh(mesh_1):
    kern_ref = kernels.AttentionKernel(
        backend="xla",
        causal=True,
        sliding_window=128,
        float32_logits=True,
    )

    @jax.jit
    def run_ref(q_in, k_in, v_in, s_in, c_in):
      def loss(qa, ka, va):
        out = kernels.dot_product_attention(qa, ka, va, kernel=kern_ref, segment_ids=s_in)
        return jnp.sum(out * c_in), out

      (l_val, out_val), grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
      return l_val, out_val, grads

    ref_loss, ref_out, (ref_dq, ref_dk, ref_dv) = run_ref(q_np, k_np, v_np, seg_np, cot_np)

  for ici_map in ({"fsdp": 2, "context": 2}, {"context": 2, "tensor": 2}):
    mesh_exp = create_mesh(ici=ici_map, devices=devices[:4], explicit=True)
    shd = DefaultSharding()
    q_spec = shd("q", ("batch", "length", "heads", "head_dim"), kernels.TensorType.ACTIVATION)
    kv_spec = shd("k", ("batch", "kv_length", "kv_heads", "head_dim"), kernels.TensorType.ACTIVATION)
    kern_sp = kernels.AttentionKernel(
        backend="splash",
        batch=q_spec[0],
        length=q_spec[1],
        heads=q_spec[2],
        kv_length=kv_spec[1],
        kv_heads=kv_spec[2],
        causal=True,
        sliding_window=128,
    )
    with jax.set_mesh(mesh_exp):
      q_sh = shd.constrain(q_np, "q", ("batch", "length", "heads", "head_dim"))
      k_sh = shd.constrain(k_np, "k", ("batch", "length", "kv_heads", "head_dim"))
      v_sh = shd.constrain(v_np, "v", ("batch", "length", "kv_heads", "head_dim"))
      s_sh = shd.constrain(seg_np, "s", ("batch", "length"))
      c_sh = shd.constrain(cot_np, "c", ("batch", "length", "heads", "head_dim"))

      @jax.jit
      def run_sp(q_in, k_in, v_in, s_in, c_in, kern=kern_sp):
        def loss(qa, ka, va):
          out = kernels.dot_product_attention(qa, ka, va, kernel=kern, segment_ids=s_in)
          return jnp.sum(out * c_in), out

        (l_val, out_val), grads = jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True)(q_in, k_in, v_in)
        return l_val, out_val, grads

      sp_loss, sp_out, (sp_dq, sp_dk, sp_dv) = run_sp(q_sh, k_sh, v_sh, s_sh, c_sh)

    np.testing.assert_allclose(float(sp_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(sp_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(sp_dq), np.asarray(ref_dq), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(sp_dk), np.asarray(ref_dk), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(sp_dv), np.asarray(ref_dv), rtol=1e-4, atol=1e-4)


def test_qwen3_flops_sliding_window_vs_global():
  """Verifies `qwen3_flops` discounts causal attention FLOPs under `local_sliding`."""
  from maxtext.m3.models.qwen3 import qwen3_flops  # pylint: disable=import-outside-toplevel

  base_kw = {
      "per_device_batch_size": 1,
      "max_target_length": 4096,
      "emb_dim": 1024,
      "mlp_dim": 3072,
      "num_decoder_layers": 28,
      "num_query_heads": 16,
      "num_kv_heads": 8,
      "head_dim": 128,
      "mlp_activations": ("silu", "linear"),
      "vocab_size": 151936,
      "gradient_accumulation_steps": 1,
  }
  cfg_global = types.SimpleNamespace(attention_type="global", sliding_window_size=128, **base_kw)
  cfg_swa = types.SimpleNamespace(attention_type="local_sliding", sliding_window_size=128, **base_kw)
  _, w_glob, attn_glob = qwen3_flops.calculate_qwen3_tflops_per_device(cfg_global, log=False)
  _, w_swa, attn_swa = qwen3_flops.calculate_qwen3_tflops_per_device(cfg_swa, log=False)
  assert w_glob == w_swa
  expected_swa = 4 * 1 * (4096 * 128 - 0.5 * (128**2)) * 16 * 128 * 28 * 3 / 10**12
  np.testing.assert_allclose(attn_swa, expected_swa, rtol=1e-12, atol=1e-12)
  assert attn_swa < attn_glob / 15.0


def test_dot_product_attention_eager_grad_under_abstract_mesh_single_device_inputs():
  """Verifies eager jax.value_and_grad under use_abstract_mesh on SingleDeviceSharding inputs does not fail."""
  devices = jax.devices()
  mesh = create_mesh(ici={"fsdp": len(devices)}, devices=devices)
  q = jax.device_put(jnp.ones((2, 8, 4, 16), dtype=jnp.float32) * 0.1, devices[0])
  k = jax.device_put(jnp.ones((2, 8, 2, 16), dtype=jnp.float32) * 0.1, devices[0])
  v = jax.device_put(jnp.ones((2, 8, 2, 16), dtype=jnp.float32) * 0.1, devices[0])
  kern = kernels.AttentionKernel(backend=kernels.KernelBackend.JAX, causal=True)

  with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
    loss, (dq, dk, dv) = jax.value_and_grad(
        lambda qa, ka, va: jnp.sum(kernels.dot_product_attention(qa, ka, va, kernel=kern)),
        argnums=(0, 1, 2),
    )(q, k, v)
  assert np.isfinite(float(loss))
  assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape


def test_upstream_splash_resolution_and_block_divisibility():
  """Upstream Tokamax Splash is preferred when available, filters SplashConfig fields, and resolves lazily."""
  from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=import-outside-toplevel

  assert not hasattr(modeling_qwen3_8_flash_next, "tokamax_splash_kernel")
  assert not hasattr(modeling_qwen3_8_flash_next, "tokamax_splash_mask")
  assert kernels.splash_available()
  splash_mod, _ = kernels.splash_modules()
  if kernels.splash_is_upstream():
    assert splash_mod.__name__.startswith("tokamax._src.ops.splash_attention.")
  else:
    assert splash_mod.__name__.startswith("maxtext.kernels.tokamax_splash_attention.")

  cfg = kernels.SplashConfig(bwd_dkv_megacore=False)
  resolved = cfg.resolve(512, 512, attn_logits_soft_cap=None, interpret=True)
  assert resolved.block_q == 512
  assert resolved.block_kv == 512

  if kernels.splash_is_upstream():
    with pytest.raises(ValueError, match="bwd_dkv_megacore"):
      kernels.SplashConfig(bwd_dkv_megacore=True).resolve(512, 512, attn_logits_soft_cap=None, interpret=True)
  else:
    import dataclasses  # pylint: disable=import-outside-toplevel

    @dataclasses.dataclass(frozen=True)
    class _SlimSplashConfig:
      block_q: int = 512
      block_kv: int = 512

    fake_splash = types.SimpleNamespace(
        __name__="tokamax._src.ops.splash_attention.fake",
        SplashConfig=_SlimSplashConfig,
        QKVLayout=splash_mod.QKVLayout,
    )
    with mock.patch.object(kernels, "_import_splash", return_value=(fake_splash, object(), object)):
      with pytest.raises(ValueError, match="bwd_dkv_megacore"):
        kernels.SplashConfig(bwd_dkv_megacore=True).resolve(512, 512, attn_logits_soft_cap=None, interpret=True)

  assert kernels.largest_splash_block(1024, 512) == 512
  assert kernels.largest_splash_block(768, 512) == 384
  assert kernels.largest_splash_block(640, 512) == 128
  assert kernels.largest_splash_block(256, 512) == 256
  assert kernels.largest_splash_block(128, 512) == 128


def test_tpu_generation_parsing_and_grouped_matmul_v4_f32_guards():
  """Verifies TPU gen detection, v4 fallback, strict backend naming, and float32 precision routing."""
  assert kernels._parse_tpu_generation("TPU v4") == 4  # pylint: disable=protected-access
  assert kernels._parse_tpu_generation("TPU v5 lite") == 5  # pylint: disable=protected-access
  assert kernels._parse_tpu_generation("TPU v6 lite") == 6  # pylint: disable=protected-access
  assert kernels._parse_tpu_generation("TPU7x") == 7  # pylint: disable=protected-access
  assert kernels._parse_tpu_generation("cpu") is None  # pylint: disable=protected-access

  v4_mesh = types.SimpleNamespace(
      empty=False,
      devices=None,
      abstract_device=types.SimpleNamespace(device_kind="TPU v4"),
  )
  assert not kernels._tpu_generation_at_least(5, v4_mesh)  # pylint: disable=protected-access
  v5_mesh = types.SimpleNamespace(
      empty=False,
      devices=None,
      abstract_device=types.SimpleNamespace(device_kind="TPU v5 lite"),
  )
  assert kernels._tpu_generation_at_least(5, v5_mesh)  # pylint: disable=protected-access
  assert not kernels._tpu_generation_at_least(6, v5_mesh)  # pylint: disable=protected-access

  lhs_bf = jnp.ones((8, 16), dtype=jnp.bfloat16)
  rhs_bf = jnp.ones((2, 16, 16), dtype=jnp.bfloat16)
  lhs_f32 = jnp.ones((8, 16), dtype=jnp.float32)
  rhs_f32 = jnp.ones((2, 16, 16), dtype=jnp.float32)
  gs = jnp.array([4, 4], dtype=jnp.int32)

  # On TPU gen < 5 (v4), gmm_v2 routes directly to jax.lax.ragged_dot without importing Tokamax
  # (tokamax Mosaic ragged_dot VJP also requires gen >= 5) or calling the gmm_v2 custom VJP.
  with (
      mock.patch.object(kernels, "_tpu_generation_at_least", return_value=False),
      mock.patch.object(kernels, "_tokamax_cross_compile_enabled", return_value=True),
      mock.patch.object(kernels, "tokamax_available", return_value=True),
      mock.patch.object(kernels, "_import_tokamax", side_effect=AssertionError("must not import tokamax on v4")),
      mock.patch.object(
          kernels, "_pallas_grouped_matmul", side_effect=AssertionError("must not call gmm_v2 custom VJP on v4")
      ),
  ):
    out_v4_bf = kernels.grouped_matmul(lhs_bf, rhs_bf, gs, backend="gmm_v2", is_tpu=True)
    assert out_v4_bf.shape == (8, 16)
    out_v4_f32 = kernels.grouped_matmul(lhs_f32, rhs_f32, gs, backend="gmm_v2", is_tpu=True)
    assert out_v4_f32.shape == (8, 16)

  # On TPU gen >= 5, float32 gmm_v2 routes through _pallas_grouped_matmul (upstream tokamax._src.ops.gmm_v2)
  # so fwd+bwd preserve float32 precision under default_matmul_precision('float32').
  custom_vjp_calls = 0

  def _fake_custom_vjp(l, r, g, bk, is_t, od, prec=None):
    nonlocal custom_vjp_calls
    del bk, is_t, prec
    custom_vjp_calls += 1
    return jax.lax.ragged_dot(l, r, g, preferred_element_type=jnp.float32).astype(od)

  with (
      mock.patch.object(kernels, "_tpu_generation_at_least", return_value=True),
      mock.patch.object(kernels, "_tokamax_cross_compile_enabled", return_value=True),
      mock.patch.object(kernels, "tokamax_gmm_v2_available", return_value=True),
      mock.patch.object(kernels, "_import_tokamax", side_effect=AssertionError("f32 gmm_v2 must not call mosaic_tpu_v2")),
      mock.patch.object(kernels, "_pallas_grouped_matmul", side_effect=_fake_custom_vjp),
  ):
    out_f32 = kernels.grouped_matmul(lhs_f32, rhs_f32, gs, backend="gmm_v2", is_tpu=True)
    assert out_f32.shape == (8, 16)
  assert custom_vjp_calls == 1

  # On TPU gen >= 5, bfloat16 inputs with preferred_element_type=float32 also route through
  # _pallas_grouped_matmul (avoiding mixed-dtype tgmm_v2 sublane mismatch in mosaic_tpu_v2 bwd)
  # while keeping bfloat16 MXU precision (force_fp32=False), float32 forward output, and bfloat16 grads.
  seen_ctx_args: list[tuple[jnp.dtype, bool]] = []
  seen_bwd_grad_dtypes: list[tuple[str, jnp.dtype]] = []
  orig_prec_ctx = kernels._pallas_matmul_precision_context  # pylint: disable=protected-access

  def _spy_prec_ctx(dt, *, force_fp32=False):
    seen_ctx_args.append((jnp.dtype(dt), bool(force_fp32)))
    return orig_prec_ctx(dt, force_fp32=force_fp32)

  def _fake_gmm_v2(*, lhs, rhs, group_sizes, rhs_scale, preferred_element_type, maybe_quantize_lhs, transpose_rhs=False):
    del rhs_scale, maybe_quantize_lhs
    if transpose_rhs:
      seen_bwd_grad_dtypes.append(("gmm_bwd_lhs", lhs.dtype))
    eff_rhs = rhs.swapaxes(1, 2) if transpose_rhs else rhs
    return jax.lax.ragged_dot(lhs, eff_rhs, group_sizes, preferred_element_type=jnp.float32).astype(
        preferred_element_type
    )

  def _fake_tgmm_v2(*, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type):
    del rhs_scale, precision
    seen_bwd_grad_dtypes.append(("tgmm_bwd_lhs", lhs.dtype))
    seen_bwd_grad_dtypes.append(("tgmm_bwd_rhs", rhs.dtype))
    _, vjp_fn = jax.vjp(
        lambda w: jax.lax.ragged_dot(lhs, w, group_sizes, preferred_element_type=jnp.float32),
        jnp.zeros((num_actual_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
    )
    (drhs,) = vjp_fn(rhs.astype(jnp.float32))
    return drhs.astype(preferred_element_type)

  fake_backends = (types.SimpleNamespace(gmm_v2=_fake_gmm_v2), types.SimpleNamespace(tgmm_v2=_fake_tgmm_v2))
  cot = jnp.ones((8, 16), dtype=jnp.float32)

  def _mixed_loss(l, r):
    out = kernels.grouped_matmul(l, r, gs, backend="gmm_v2", is_tpu=True, preferred_element_type=jnp.float32)
    return jnp.sum(out * cot), out

  with (
      mock.patch.object(kernels, "_tpu_generation_at_least", return_value=True),
      mock.patch.object(kernels, "_tokamax_cross_compile_enabled", return_value=True),
      mock.patch.object(kernels, "tokamax_gmm_v2_available", return_value=True),
      mock.patch.object(
          kernels, "_import_tokamax", side_effect=AssertionError("mixed-out gmm_v2 must not call mosaic_tpu_v2")
      ),
      mock.patch.object(kernels, "_load_gmm_v2_backends", return_value=fake_backends),
      mock.patch.object(kernels, "_pallas_matmul_precision_context", side_effect=_spy_prec_ctx),
  ):
    (_, out_mixed), (dl_mixed, dr_mixed) = jax.value_and_grad(_mixed_loss, argnums=(0, 1), has_aux=True)(lhs_bf, rhs_bf)
  assert out_mixed.dtype == jnp.float32
  assert dl_mixed.dtype == jnp.bfloat16
  assert dr_mixed.dtype == jnp.bfloat16
  assert seen_ctx_args == [(jnp.dtype(jnp.bfloat16), False), (jnp.dtype(jnp.bfloat16), False)]
  assert seen_bwd_grad_dtypes == [
      ("gmm_bwd_lhs", jnp.bfloat16),
      ("tgmm_bwd_lhs", jnp.bfloat16),
      ("tgmm_bwd_rhs", jnp.bfloat16),
  ]

  # Verify _load_gmm_v2_backends falls back to the fork only when upstream tokamax._src.ops.gmm_v2 is unavailable
  # (guarded with try/except so removing the deprecated fork modules later does not break this test).
  try:
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as fork_gmm_v2  # pylint: disable=import-outside-toplevel
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as fork_tgmm_v2  # pylint: disable=import-outside-toplevel
  except ImportError:
    fork_gmm_v2 = fork_tgmm_v2 = None

  if fork_gmm_v2 is not None and fork_tgmm_v2 is not None:
    with mock.patch.dict(
        sys.modules,
        {
            "tokamax._src.ops.gmm_v2": None,
            "tokamax._src.ops.gmm_v2.gmm_v2": None,
            "tokamax._src.ops.gmm_v2.tgmm_v2": None,
        },
    ):
      assert not kernels.tokamax_gmm_v2_available()
      fb_gmm, fb_tgmm = kernels._load_gmm_v2_backends()  # pylint: disable=protected-access
    assert fb_gmm is fork_gmm_v2
    assert fb_tgmm is fork_tgmm_v2


def test_linear_cross_entropy_fsdp_shard_map_grad_parity_and_guards():
  """`linear_cross_entropy` matches dense CE in fwd + (dx, dw), supports explicit sharding, and guards TPU gen >= 5."""
  if jax.device_count() < 4:
    pytest.skip("Requires >= 4 devices for 2x2 FSDP+expert mesh test.")
  mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])
  sharding = DefaultSharding()

  b, s, h_dim, v_dim = 4, 8, 128, 256
  h = jax.random.normal(jax.random.key(10), (b, s, h_dim), dtype=jnp.float32) * 0.2
  w = jax.random.normal(jax.random.key(11), (h_dim, v_dim), dtype=jnp.float32) * 0.2
  targets = jax.random.randint(jax.random.key(12), (b, s), 0, v_dim, dtype=jnp.int32)
  mask = jnp.ones((b, s), dtype=jnp.float32).at[:, -2:].set(0.0)
  targets_oob = jnp.where(mask != 0, targets, -1)

  if kernels.tokamax_linear_ce_available():
    for reduction in ("mean", "sum"):
      ref_val, (ref_dh, ref_dw) = jax.value_and_grad(
          lambda x_in, w_in, red=reduction: kernels.linear_cross_entropy(
              x_in, targets_oob, w_in, mask=mask, reduction=red, backend="jax"
          ),
          argnums=(0, 1),
      )(h, w)

      with jax.set_mesh(mesh):
        got_val, (got_dh, got_dw) = jax.value_and_grad(
            lambda x_in, w_in, red=reduction: kernels.linear_cross_entropy(
                x_in,
                targets_oob,
                w_in,
                mask=mask,
                sharding=sharding,
                mesh=mesh,
                reduction=red,
                backend="tokamax",
                _implementation="xla",
            ),
            argnums=(0, 1),
        )(h, w)

      np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(got_dh), np.asarray(ref_dh), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(got_dw), np.asarray(ref_dw), rtol=1e-4, atol=1e-4)

    # Explicit sharding regression: conflicting non-None sharding on `mask` (`("fsdp", None)` vs
    # `(("fsdp", "expert"), None)` on `per_tok`) must be resharded rather than raising ShardingTypeError.
    explicit_mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("fsdp", "expert"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    h_exp = jax.device_put(h, jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec(("fsdp", "expert"))))
    t_exp = jax.device_put(
        targets_oob, jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec(("fsdp", "expert")))
    )
    m_partial = jax.device_put(mask, jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec("fsdp", None)))
    w_exp = jax.device_put(w, jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec(("fsdp", "expert"))))
    with jax.set_mesh(explicit_mesh):
      exp_loss = jax.jit(
          lambda hi, ti, mi, wi: kernels.linear_cross_entropy(
              hi, ti, wi, mask=mi, sharding=sharding, mesh=explicit_mesh, backend="tokamax", _implementation="xla"
          )
      )(h_exp, t_exp, m_partial, w_exp)
    ref_mean = kernels.linear_cross_entropy(h, targets_oob, w, mask=mask, reduction="mean", backend="jax")
    np.testing.assert_allclose(np.asarray(exp_loss), np.asarray(ref_mean), rtol=1e-4, atol=1e-4)

  # Guard tests: CPU mesh and TPU v4 (gen < 5) rejected; opt-in default is False.
  assert not kernels.can_use_tokamax_linear_ce(
      (2560, 248320), dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, sharding=sharding, mesh=mesh
  )
  with (
      mock.patch.object(kernels, "_tokamax_tpu_op_supported", return_value=True),
      mock.patch.object(kernels, "tokamax_linear_ce_available", return_value=True),
  ):
    with mock.patch.object(kernels, "_tpu_generation_at_least", return_value=False):
      assert not kernels.can_use_tokamax_linear_ce(
          (2560, 248320), dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, sharding=sharding, mesh=mesh
      )
    assert kernels.can_use_tokamax_linear_ce(
        (2560, 248320), dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, sharding=sharding, mesh=mesh
    )
    assert not kernels.can_use_tokamax_linear_ce(
        (2560, 248320),
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        sharding=sharding,
        mesh=mesh,
        z_loss_multiplier=1e-4,
    )
    assert not kernels.can_use_tokamax_linear_ce(
        (64, 256), dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, sharding=sharding, mesh=mesh
    )

    dummy_model = types.SimpleNamespace(
        lm_head=types.SimpleNamespace(kernel=jnp.zeros((128, 256), dtype=jnp.bfloat16), bias=None),
        sharding=sharding,
        mesh=mesh,
    )
    dummy_cfg_default = types.SimpleNamespace(
        num_vocab_tiling=1,
        z_loss_multiplier=0.0,
        final_logits_soft_cap=None,
        parameter_memory_host_offload=False,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
    )
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg_default)
    dummy_cfg = types.SimpleNamespace(**vars(dummy_cfg_default), use_tokamax_linear_ce=True)
    assert kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=False)
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_model.SUPPORTS_DEFER_LM_HEAD_TO_LOSS = True
    assert kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.parameter_memory_host_offload = True
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.parameter_memory_host_offload = False
    dummy_cfg.lora = types.SimpleNamespace(enable_lora=True)
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.lora = {"enable_lora": True}
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.lora = types.SimpleNamespace(enable_lora=False)
    dummy_cfg.enable_lora = True
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.enable_lora = False
    dummy_cfg.logits_dot_in_fp32 = True
    assert not kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)
    dummy_cfg.logits_dot_in_fp32 = False
    assert kernels.model_supports_tokamax_linear_ce(dummy_model, dummy_cfg, require_defer_lm_head=True)

    # Typed `(ModelConfig, TrainingConfig)` support: `model.config` has no `use_tokamax_linear_ce`,
    # so `model_supports_tokamax_linear_ce` consults `train_cfg` / `model.train_cfg` and typed dtypes.
    from maxtext.configs import types as config_types  # pylint: disable=import-outside-toplevel
    from maxtext.m3.configs.training_config import (  # pylint: disable=import-outside-toplevel
        TrainingConfig,
        TransformConfig,
    )
    from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import (  # pylint: disable=import-outside-toplevel
        Qwen3_8FlashNextConfig,
    )

    typed_model_cfg = Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini()
    typed_model = types.SimpleNamespace(
        config=typed_model_cfg,
        train_cfg=TrainingConfig(use_tokamax_linear_ce=True),
        SUPPORTS_DEFER_LM_HEAD_TO_LOSS=True,
        lm_head=types.SimpleNamespace(kernel=jnp.zeros((128, 256), dtype=jnp.bfloat16), bias=None),
        sharding=sharding,
        mesh=mesh,
    )
    assert kernels.model_supports_tokamax_linear_ce(typed_model, typed_model.config, require_defer_lm_head=True)
    # Explicit `train_cfg` overrides `model.train_cfg`.
    assert not kernels.model_supports_tokamax_linear_ce(
        typed_model, typed_model.config, train_cfg=TrainingConfig(use_tokamax_linear_ce=False)
    )
    typed_model.train_cfg = None
    assert not kernels.model_supports_tokamax_linear_ce(typed_model, typed_model.config)
    assert kernels.model_supports_tokamax_linear_ce(
        typed_model, typed_model.config, train_cfg=TrainingConfig(use_tokamax_linear_ce=True)
    )
    # Guards on `TrainingConfig` (`z_loss_multiplier`, `num_vocab_tiling`, `transforms.parameter_memory_host_offload`)
    # and typed `ModelConfig.compute_dtype` remain enforced.
    assert not kernels.model_supports_tokamax_linear_ce(
        typed_model, typed_model.config, train_cfg=TrainingConfig(use_tokamax_linear_ce=True, z_loss_multiplier=1e-4)
    )
    assert not kernels.model_supports_tokamax_linear_ce(
        typed_model, typed_model.config, train_cfg=TrainingConfig(use_tokamax_linear_ce=True, num_vocab_tiling=2)
    )
    assert not kernels.model_supports_tokamax_linear_ce(
        typed_model,
        typed_model.config,
        train_cfg=TrainingConfig(
            use_tokamax_linear_ce=True, transforms=TransformConfig(parameter_memory_host_offload=True)
        ),
    )
    fp16_model_cfg = typed_model_cfg.model_copy(update={"compute_dtype": config_types.DType.FLOAT16})
    typed_model.config = fp16_model_cfg
    assert not kernels.model_supports_tokamax_linear_ce(
        typed_model, fp16_model_cfg, train_cfg=TrainingConfig(use_tokamax_linear_ce=True)
    )


def test_gated_delta_net_cpu_fallback_and_mocked_tpu_cp_contract():
  """`gated_delta_net` delegates to `tokamax_gdn.tokamax_chunk_gated_delta_rule` with pre-sigmoid `beta_logits`."""
  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  q = jax.random.normal(jax.random.key(0), (4, 128, 2, 128), dtype=jnp.float32)
  k = jax.random.normal(jax.random.key(1), (4, 128, 2, 128), dtype=jnp.float32)
  v = jax.random.normal(jax.random.key(2), (4, 128, 4, 128), dtype=jnp.float32)
  g = -jax.nn.softplus(jax.random.normal(jax.random.key(3), (4, 128, 4), dtype=jnp.float32))
  b_logits = jax.random.normal(jax.random.key(4), (4, 128, 4), dtype=jnp.float32)

  assert kernels.gated_delta_net(q, k, v, g, b_logits, backend="auto") is None
  assert kernels.gated_delta_net(q, k, v, g, b_logits, backend="jax") is None
  with pytest.raises(ValueError, match="TPU gen >= 6"):
    kernels.gated_delta_net(q, k, v, g, b_logits, backend="tokamax")

  if jax.device_count() < 4:
    pytest.skip("Requires >= 4 devices for 2x2 FSDP+CP mesh test.")
  mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])

  # Older Tokamax without `gated_delta_net` returns False/None under auto and raises ImportError under tokamax.
  legacy_tk = types.SimpleNamespace(ops=types.SimpleNamespace())
  with mock.patch.object(kernels, "_import_tokamax", return_value=legacy_tk):
    assert kernels.tokamax_gdn_available() is False
    assert (
        kernels.gated_delta_net(q, k, v, g, b_logits, chunk_size=64, backend="auto", _implementation="xla", mesh=mesh)
        is None
    )
    with pytest.raises(ImportError, match="gated_delta_net"):
      kernels.gated_delta_net(q, k, v, g, b_logits, chunk_size=64, backend="tokamax", _implementation="xla", mesh=mesh)

  # Older Tokamax whose `gated_delta_net` lacks `residual_checkpoint_name` also falls back cleanly.
  def _old_native_gdn(
      query=None,
      key=None,
      value=None,
      gate=None,
      beta=None,
      *,
      initial_state=None,
      output_final_state=False,
      use_qk_l2norm=True,
      use_gate_in_kernel=False,
      use_beta_sigmoid_in_kernel=True,
      chunk_size=None,
      segment_ids=None,
      context_parallel_metadata=None,
      implementation=None,
  ):
    del query, key, gate, beta, initial_state, output_final_state, use_qk_l2norm
    del use_gate_in_kernel, use_beta_sigmoid_in_kernel, chunk_size, segment_ids
    del context_parallel_metadata, implementation
    return value, None

  old_sig_tk = types.SimpleNamespace(ops=types.SimpleNamespace(gated_delta_net=_old_native_gdn))
  with mock.patch.object(kernels, "_import_tokamax", return_value=old_sig_tk):
    assert kernels.tokamax_gdn_available() is False
    assert (
        kernels.gated_delta_net(q, k, v, g, b_logits, chunk_size=64, backend="auto", _implementation="xla", mesh=mesh)
        is None
    )
    with pytest.raises(ImportError, match="gated_delta_net"):
      kernels.gated_delta_net(q, k, v, g, b_logits, chunk_size=64, backend="tokamax", _implementation="xla", mesh=mesh)

  # Older ContextParallelMetadata without `cp_residual_checkpoint_name` is rejected for sequence-CP.
  class _OldCpMeta:

    def __init__(self, mesh, axis_name="context"):
      self.mesh = mesh
      self.axis_name = axis_name

  with mock.patch.object(tokamax_gdn, "_tokamax_cp_metadata_cls", return_value=_OldCpMeta):
    assert kernels._tokamax_gdn_cp_supported() is False  # pylint: disable=protected-access

  # Route end-to-end through `tokamax_gdn.tokamax_chunk_gated_delta_rule` for non-CP GQA and multi-batch CP.
  native_calls: list[dict[str, object]] = []

  class _FakeCpMeta:

    def __init__(self, mesh, axis_name="context", cp_residual_checkpoint_name=None):
      self.mesh = mesh
      self.axis_name = axis_name
      self.cp_residual_checkpoint_name = cp_residual_checkpoint_name

  def _fake_native_gdn(
      query=None,
      key=None,
      value=None,
      gate=None,
      beta=None,
      *,
      initial_state=None,
      output_final_state=False,
      use_qk_l2norm=True,
      use_gate_in_kernel=False,
      use_beta_sigmoid_in_kernel=True,
      chunk_size=None,
      segment_ids=None,
      context_parallel_metadata=None,
      residual_checkpoint_name=None,
      implementation=None,
  ):
    del initial_state, output_final_state
    native_calls.append(
        {
            "q_shape": query.shape,
            "k_shape": key.shape,
            "v_shape": value.shape,
            "g_shape": gate.shape,
            "beta_shape": beta.shape,
            "use_qk_l2norm": use_qk_l2norm,
            "use_gate_in_kernel": use_gate_in_kernel,
            "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel,
            "chunk_size": chunk_size,
            "seg_shape": None if segment_ids is None else segment_ids.shape,
            "cp_meta": context_parallel_metadata,
            "residual_checkpoint_name": residual_checkpoint_name,
            "implementation": implementation,
        }
    )
    return value, None

  native_tk = types.SimpleNamespace(ops=types.SimpleNamespace(gated_delta_net=_fake_native_gdn))
  with (
      mock.patch.object(kernels, "_tpu_gdn_supported", return_value=True),
      mock.patch.object(kernels, "_import_tokamax", return_value=native_tk),
      mock.patch.object(tokamax_gdn, "_tokamax_gdn_op", return_value=_fake_native_gdn),
      mock.patch.object(tokamax_gdn, "_tokamax_cp_metadata_cls", return_value=_FakeCpMeta),
      jax.set_mesh(mesh),
  ):
    assert kernels.tokamax_gdn_available() is True
    out_nc = kernels.gated_delta_net(
        q, k, v, g, b_logits, chunk_size=128, batch_axes=("fsdp",), length_axes=(), backend="tokamax", mesh=mesh
    )
    assert out_nc is not None
    np.testing.assert_allclose(np.asarray(out_nc), np.asarray(v), rtol=0, atol=0)

    seg = jnp.ones((4, 128), dtype=jnp.int32)
    out_cp = kernels.gated_delta_net(
        q,
        k,
        v,
        g,
        b_logits,
        chunk_size=64,
        batch_axes=("fsdp",),
        length_axes=("expert",),
        segment_ids=seg,
        backend="tokamax",
        mesh=mesh,
    )
    assert out_cp is not None
    np.testing.assert_allclose(np.asarray(out_cp), np.asarray(v), rtol=0, atol=0)

    # Packed inputs (segment_ids != None) reject chunk_size=256 even without CP.
    q_long = jnp.zeros((4, 512, 2, 128), dtype=jnp.float32)
    v_long = jnp.zeros((4, 512, 4, 128), dtype=jnp.float32)
    g_long = jnp.zeros((4, 512, 4), dtype=jnp.float32)
    seg_long = jnp.ones((4, 512), dtype=jnp.int32)
    assert (
        kernels.gated_delta_net(
            q_long,
            q_long,
            v_long,
            g_long,
            g_long,
            chunk_size=256,
            batch_axes=("fsdp",),
            length_axes=(),
            segment_ids=seg_long,
            backend="auto",
            mesh=mesh,
        )
        is None
    )

    # CP rejects chunk_size=256 (only (16, 32, 64, 128) allowed for sequence-CP).
    assert (
        kernels.gated_delta_net(
            q_long,
            q_long,
            v_long,
            g_long,
            g_long,
            chunk_size=256,
            batch_axes=("fsdp",),
            length_axes=("expert",),
            backend="auto",
            mesh=mesh,
        )
        is None
    )
    with pytest.raises(ValueError, match="chunk_size"):
      kernels.gated_delta_net(
          q_long,
          q_long,
          v_long,
          g_long,
          g_long,
          chunk_size=256,
          batch_axes=("fsdp",),
          length_axes=("expert",),
          backend="tokamax",
          mesh=mesh,
      )

    # Unsupported key.dtype (e.g., float16) falls back under auto and raises under tokamax.
    k_f16 = k.astype(jnp.float16)
    assert (
        kernels.gated_delta_net(
            q, k_f16, v, g, b_logits, chunk_size=128, batch_axes=("fsdp",), length_axes=(), backend="auto", mesh=mesh
        )
        is None
    )
    with pytest.raises(ValueError, match="key=float16"):
      kernels.gated_delta_net(
          q, k_f16, v, g, b_logits, chunk_size=128, batch_axes=("fsdp",), length_axes=(), backend="tokamax", mesh=mesh
      )

  assert len(native_calls) == 2
  assert native_calls[0]["q_shape"] == (2, 128, 2, 128)
  assert native_calls[0]["v_shape"] == (2, 128, 4, 128)
  assert native_calls[0]["chunk_size"] == 128
  assert native_calls[0]["seg_shape"] is None
  assert native_calls[0]["cp_meta"] is None
  assert native_calls[0]["use_gate_in_kernel"] is False
  assert native_calls[0]["use_beta_sigmoid_in_kernel"] is True
  assert native_calls[0]["residual_checkpoint_name"] == "gdn_chunk_states"
  assert native_calls[0]["implementation"] == "mosaic"
  assert native_calls[1]["q_shape"] == (2, 64, 2, 128)
  assert native_calls[1]["seg_shape"] == (2, 64)
  assert native_calls[1]["cp_meta"].axis_name == "expert"
  assert native_calls[1]["cp_meta"].cp_residual_checkpoint_name == "context"

  # Multi-device mesh with `batch_axes=(), length_axes=()` (e.g. pure-TP or b=1 eval on FSDP) must still enter
  # `ensure_explicit_spec` + `jax.shard_map` with replicated specs so Mosaic `pallas_call` lowers on multi-device
  # and `AxisType.Explicit` meshes.
  explicit_mesh = jax.sharding.Mesh(
      np.array(jax.devices()[:4]).reshape(2, 2),
      ("fsdp", "expert"),
      axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
  )
  sharded_fsdp4 = jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec("fsdp", None, None, None))
  sharded_fsdp3 = jax.sharding.NamedSharding(explicit_mesh, jax.sharding.PartitionSpec("fsdp", None, None))
  q_exp = jax.device_put(q, sharded_fsdp4)
  k_exp = jax.device_put(k, sharded_fsdp4)
  v_exp = jax.device_put(v, sharded_fsdp4)
  g_exp = jax.device_put(g, sharded_fsdp3)
  b_exp = jax.device_put(b_logits, sharded_fsdp3)

  native_calls.clear()
  with (
      mock.patch.object(kernels, "_tpu_gdn_supported", return_value=True),
      mock.patch.object(kernels, "_import_tokamax", return_value=native_tk),
      mock.patch.object(tokamax_gdn, "_tokamax_gdn_op", return_value=_fake_native_gdn),
      mock.patch.object(tokamax_gdn, "_tokamax_cp_metadata_cls", return_value=_FakeCpMeta),
      mock.patch.object(kernels, "ensure_explicit_spec", wraps=kernels.ensure_explicit_spec) as ensure_spy,
      mock.patch.object(jax, "shard_map", wraps=jax.shard_map) as smap_spy,
  ):
    with jax.set_mesh(mesh):
      out_rep_auto = kernels.gated_delta_net(
          q, k, v, g, b_logits, chunk_size=128, batch_axes=(), length_axes=(), backend="tokamax", mesh=mesh
      )
    assert out_rep_auto is not None
    np.testing.assert_allclose(np.asarray(out_rep_auto), np.asarray(v), rtol=0, atol=0)
    assert smap_spy.call_count == 1
    assert ensure_spy.call_count == 5

    with jax.set_mesh(explicit_mesh):
      out_rep_exp = jax.jit(
          lambda qi, ki, vi, gi, bi: kernels.gated_delta_net(
              qi,
              ki,
              vi,
              gi,
              bi,
              chunk_size=128,
              batch_axes=(),
              length_axes=(),
              backend="tokamax",
              mesh=explicit_mesh,
          )
      )(q_exp, k_exp, v_exp, g_exp, b_exp)
    assert out_rep_exp is not None
    np.testing.assert_allclose(np.asarray(out_rep_exp), np.asarray(v), rtol=0, atol=0)
    assert smap_spy.call_count == 2
    assert ensure_spy.call_count == 10
  assert len(native_calls) == 2
  assert native_calls[0]["q_shape"] == (4, 128, 2, 128)
  assert native_calls[1]["q_shape"] == (4, 128, 2, 128)


def test_gated_delta_net_relabels_segment_gaps_non_cp_and_cp():
  """`gated_delta_net` monotonically relabels `segment_ids` across zero-padding gaps (non-CP, CP, Auto, Explicit)."""
  from maxtext.kernels.attention import tokamax_gdn  # pylint: disable=import-outside-toplevel

  relabel = kernels._relabel_segment_ids_on_resets  # pylint: disable=protected-access
  # Non-CP cases: interior gap, leading zero, reused ID, trailing zero, all-zero, and negative padding.
  seg_nc = jnp.array(
      [
          [1, 0, 1, 1, 0, 1],
          [0, 1, 1, 2, 2, 1],
          [1, 1, 0, 0, -1, 1],
          [0, 0, 0, 0, 0, 0],
      ],
      dtype=jnp.int32,
  )
  expected_nc = np.array(
      [
          [1, 0, 2, 2, 0, 3],
          [0, 1, 1, 2, 2, 3],
          [1, 1, 0, 0, 0, 2],
          [0, 0, 0, 0, 0, 0],
      ],
      dtype=np.int32,
  )
  np.testing.assert_array_equal(np.asarray(relabel(seg_nc, None)), expected_nc)

  if jax.device_count() < 4:
    return

  # 4-rank CP: verify gaps before boundary, at boundary, spanning an entire all-zero middle rank, and continuous docs.
  mesh_cp4 = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("cp",))
  seg_cp4 = jnp.array(
      [
          [1, 0, 0, 0, 0, 0, 0, 1],
          [1, 1, 1, 1, 1, 1, 1, 1],
          [0, 0, 1, 1, 2, 0, 2, 2],
          [1, 2, 2, 1, 1, 0, 1, 0],
      ],
      dtype=jnp.int32,
  )
  got_cp4 = jax.shard_map(
      lambda s_l: relabel(s_l, "cp"),
      mesh=mesh_cp4,
      in_specs=jax.sharding.PartitionSpec(None, "cp"),
      out_specs=jax.sharding.PartitionSpec(None, "cp"),
      check_vma=False,
  )(seg_cp4)
  np.testing.assert_array_equal(np.asarray(got_cp4), np.asarray(relabel(seg_cp4, None)))

  # End-to-end through `gated_delta_net` under both Auto and Explicit 2x2 (fsdp, expert) CP meshes.
  class _FakeCpMeta:

    def __init__(self, mesh, axis_name="context", cp_residual_checkpoint_name=None):
      self.mesh = mesh
      self.axis_name = axis_name
      self.cp_residual_checkpoint_name = cp_residual_checkpoint_name

  def _echo_seg_gdn(
      query=None,
      key=None,
      value=None,
      gate=None,
      beta=None,
      *,
      initial_state=None,
      output_final_state=False,
      use_qk_l2norm=True,
      use_gate_in_kernel=False,
      use_beta_sigmoid_in_kernel=True,
      chunk_size=None,
      segment_ids=None,
      context_parallel_metadata=None,
      residual_checkpoint_name=None,
      implementation=None,
  ):
    del query, key, gate, beta, initial_state, output_final_state, use_qk_l2norm
    del use_gate_in_kernel, use_beta_sigmoid_in_kernel, chunk_size, context_parallel_metadata
    del residual_checkpoint_name, implementation
    assert segment_ids is not None and value is not None
    return jnp.broadcast_to(segment_ids[:, :, None, None].astype(value.dtype), value.shape), None

  native_tk = types.SimpleNamespace(ops=types.SimpleNamespace(gated_delta_net=_echo_seg_gdn))
  q = jnp.zeros((2, 128, 2, 128), dtype=jnp.float32)
  v = jnp.zeros((2, 128, 4, 128), dtype=jnp.float32)
  g = jnp.zeros((2, 128, 4), dtype=jnp.float32)
  # Row 0: interior gap at boundary 63; Row 1: gap at 64 + continuous doc before/after.
  seg_gap = jnp.ones((2, 128), dtype=jnp.int32).at[0, 32:40].set(0).at[0, 63].set(0).at[1, 64:68].set(0)
  expected_gap = np.asarray(relabel(seg_gap, None))

  auto_mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))
  exp_mesh = jax.sharding.Mesh(
      np.array(jax.devices()[:4]).reshape(2, 2),
      ("fsdp", "expert"),
      axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
  )
  with (
      mock.patch.object(kernels, "_tpu_gdn_supported", return_value=True),
      mock.patch.object(kernels, "_import_tokamax", return_value=native_tk),
      mock.patch.object(tokamax_gdn, "_tokamax_gdn_op", return_value=_echo_seg_gdn),
      mock.patch.object(tokamax_gdn, "_tokamax_cp_metadata_cls", return_value=_FakeCpMeta),
  ):
    with jax.set_mesh(auto_mesh):
      out_auto = kernels.gated_delta_net(
          q,
          q,
          v,
          g,
          g,
          chunk_size=64,
          batch_axes=("fsdp",),
          length_axes=("expert",),
          segment_ids=seg_gap,
          backend="tokamax",
          mesh=auto_mesh,
      )
    assert out_auto is not None
    np.testing.assert_array_equal(np.asarray(out_auto[:, :, 0, 0], dtype=np.int32), expected_gap)

    shd4 = jax.sharding.NamedSharding(exp_mesh, jax.sharding.PartitionSpec("fsdp", "expert", None, None))
    shd3 = jax.sharding.NamedSharding(exp_mesh, jax.sharding.PartitionSpec("fsdp", "expert", None))
    shd2 = jax.sharding.NamedSharding(exp_mesh, jax.sharding.PartitionSpec("fsdp", "expert"))
    with jax.set_mesh(exp_mesh):
      out_exp = jax.jit(
          lambda qi, ki, vi, gi, bi, si: kernels.gated_delta_net(
              qi,
              ki,
              vi,
              gi,
              bi,
              chunk_size=64,
              batch_axes=("fsdp",),
              length_axes=("expert",),
              segment_ids=si,
              backend="tokamax",
              mesh=exp_mesh,
          )
      )(
          jax.device_put(q, shd4),
          jax.device_put(q, shd4),
          jax.device_put(v, shd4),
          jax.device_put(g, shd3),
          jax.device_put(g, shd3),
          jax.device_put(seg_gap, shd2),
      )
    assert out_exp is not None
    np.testing.assert_array_equal(np.asarray(out_exp[:, :, 0, 0], dtype=np.int32), expected_gap)


def test_gdn_chunk_inputs_avoids_bf16_l2norm_roundtrip():
  """Verifies GDN Q/K L2 normalization stays in float32 without truncating back to bfloat16."""
  rng = np.random.default_rng(0)
  b, s, h, d = 1, 16, 2, 32
  q_bf16 = jnp.array(rng.standard_normal((b, s, h, d)), dtype=jnp.bfloat16)
  k_bf16 = jnp.array(rng.standard_normal((b, s, h, d)), dtype=jnp.bfloat16)
  v_bf16 = jnp.array(rng.standard_normal((b, s, h, d)), dtype=jnp.bfloat16)
  g_f32 = jnp.array(-rng.uniform(0.01, 0.2, size=(b, s, h)), dtype=jnp.float32)
  beta_f32 = jnp.array(rng.uniform(0.1, 0.9, size=(b, s, h)), dtype=jnp.float32)

  (q_from_bf16, k_from_bf16, *_), _ = kernels.gdn_chunk_inputs(
      q_bf16, k_bf16, v_bf16, g_f32, beta_f32, chunk_size=16, use_qk_l2norm_in_kernel=True, chunk_inverse="block_doubling"
  )
  (q_from_f32, k_from_f32, *_), _ = kernels.gdn_chunk_inputs(
      q_bf16.astype(jnp.float32),
      k_bf16.astype(jnp.float32),
      v_bf16.astype(jnp.float32),
      g_f32,
      beta_f32,
      chunk_size=16,
      use_qk_l2norm_in_kernel=True,
      chunk_inverse="block_doubling",
  )
  np.testing.assert_allclose(np.asarray(q_from_bf16), np.asarray(q_from_f32), rtol=0.0, atol=1e-6)
  np.testing.assert_allclose(np.asarray(k_from_bf16), np.asarray(k_from_f32), rtol=0.0, atol=1e-6)


if __name__ == "__main__":
  import os  # pylint: disable=import-outside-toplevel
  from absl import app  # pylint: disable=import-outside-toplevel

  class _BazelShardPlugin:
    """Shards pytest items when invoked under Blaze TEST_TOTAL_SHARDS."""

    def pytest_collection_modifyitems(self, items):
      """Slices collected items for the current Blaze shard."""
      status_file = os.environ.get("TEST_SHARD_STATUS_FILE")
      if status_file:
        with open(status_file, "a", encoding="utf-8"):
          pass
      total = int(os.environ.get("TEST_TOTAL_SHARDS", "1"))
      idx = int(os.environ.get("TEST_SHARD_INDEX", "0"))
      if total > 1:
        items[:] = items[idx::total]

  app.run(
      lambda argv: sys.exit(
          pytest.main([__file__, "-v", "-p", "no:cacheprovider", *argv[1:]], plugins=[_BazelShardPlugin()])
      )
  )
