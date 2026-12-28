# Copyright 2023-2026 Google LLC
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

"""Unit and numerical parity tests for GLM-5.3-Flash MoE."""

from __future__ import annotations

import itertools
import math
import os
import re
from typing import Any
import unittest
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.models.glm5_3_flash import glm5_config
from maxtext.m3.models.glm5_3_flash import modeling_glm5_3_flash
from tests.utils import m3_test_utils
import numpy as np
import pytest

try:
  import torch
  from transformers.models.glm5_next import configuration_glm5_next as hf_cfg
  from transformers.models.glm5_next import modeling_glm5_next as hf_model

  HAS_TORCH = True
except ImportError:
  if "TEST_SRCDIR" in os.environ:
    raise
  HAS_TORCH = False


def _to_np(x):
  return x.detach().cpu().numpy()


def _tiny_glm5_cfg(**overrides: Any) -> glm5_config.Glm5ModelConfig:
  cfg = m3_test_utils.tiny_model_config("glm5.3-flash", **overrides)
  assert isinstance(cfg, glm5_config.Glm5ModelConfig)
  return cfg


def _grad_jaxpr_text(module: nnx.Module, x: jax.Array, cot: jax.Array, *call_args: jax.Array) -> str:
  """Returns the jaxpr text of `grad(sum(module(x, *call_args) * cot))` w.r.t. module state and `x`."""
  graphdef, state = nnx.split(module)

  def _pure(st, x_in):
    return jnp.sum(nnx.merge(graphdef, st)(x_in, *call_args) * cot)

  return str(jax.make_jaxpr(jax.grad(_pure, argnums=(0, 1)))(state, x))


@pytest.mark.scheduled_only
@unittest.skipUnless(HAS_TORCH, "Torch or transformers not available")
class Glm5MoeTest(absltest.TestCase):
  """Numerical parity and invariant tests for Clamped-SwiGLU MLP and MoE."""

  def setUp(self):
    super().setUp()
    self.enter_context(nnx.use_eager_sharding(True))
    self.enter_context(torch.enable_grad())
    torch.manual_seed(42)
    np.random.seed(42)

  def _assert_allclose(self, a, b, atol=1e-5, rtol=1e-5):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=rtol)

  def _mini_cfg(self) -> glm5_config.Glm5ModelConfig:
    return _tiny_glm5_cfg(n_routed_experts=8, compute_dtype="float32")

  def _hf_cfg(self, c: glm5_config.Glm5ModelConfig) -> hf_cfg.Glm5NextTextConfig:
    return hf_cfg.Glm5NextTextConfig(
        hidden_size=c.hidden_size,
        intermediate_size=c.intermediate_size,
        moe_intermediate_size=c.moe_intermediate_size,
        n_routed_experts=c.n_routed_experts,
        num_experts_per_tok=c.num_experts_per_tok,
        n_group=c.n_group,
        topk_group=c.topk_group,
        norm_topk_prob=c.norm_topk_prob,
        routed_scaling_factor=c.routed_scaling_factor,
        swiglu_limit=c.swiglu_limit,
    )

  def _copy_mlp(self, hf_m: hf_model.Glm5NextTextMLP, jax_m: modeling_glm5_3_flash.Glm5MLP):
    for p in ("gate", "up", "down"):
      w = _to_np(getattr(hf_m, f"{p}_proj").weight).T
      getattr(jax_m, f"{p}_proj").kernel.value = jnp.array(w)

  def _copy_moe(
      self,
      hf_m: hf_model.Glm5NextTextMoE,
      jax_m: modeling_glm5_3_flash.Glm5MoE,
      cfg: glm5_config.Glm5ModelConfig,
  ):
    """Copies HuggingFace MoE weights into JAX Glm5MoE module."""
    self._copy_mlp(hf_m.shared_experts, jax_m.shared_experts)
    jax_m.gate.weight.value = jnp.array(_to_np(hf_m.gate.weight).T)
    b_w = _to_np(hf_m.gate.e_score_correction_bias)
    jax_m.gate.e_score_correction_bias.value = jnp.array(b_w)
    gu_w = (
        _to_np(hf_m.experts.gate_up_proj)
        .transpose(0, 2, 1)
        .reshape(cfg.n_routed_experts, cfg.hidden_size, 2, cfg.moe_intermediate_size)
    )
    jax_m.experts.gate_up_proj.value = jnp.array(gu_w)
    d_w = _to_np(hf_m.experts.down_proj).transpose(0, 2, 1)
    jax_m.experts.down_proj.value = jnp.array(d_w)

  def test_mlp_clamped_swiglu(self):
    """Verifies forward/backward parity and clamp saturation for Glm5MLP."""
    cfg = self._mini_cfg()
    hf_mlp = hf_model.Glm5NextTextMLP(self._hf_cfg(cfg)).to(torch.float32)
    jax_mlp = modeling_glm5_3_flash.Glm5MLP(cfg, cfg.intermediate_size, rngs=nnx.Rngs(0))
    self._copy_mlp(hf_mlp, jax_mlp)

    # Standard range inputs
    x_np = np.random.randn(2, 4, cfg.hidden_size).astype(np.float32)
    x_jax, x_pt = jnp.array(x_np), torch.from_numpy(x_np)
    self._assert_allclose(jax_mlp(x_jax), _to_np(hf_mlp(x_pt)))

    cot_np = np.random.randn(*x_np.shape).astype(np.float32)
    cot_pt, cot_j = torch.from_numpy(cot_np), jnp.array(cot_np)
    x_pt_g = torch.from_numpy(x_np).requires_grad_(True)
    (hf_mlp(x_pt_g) * cot_pt).sum().backward()

    vg = nnx.value_and_grad(
        lambda m, x: jnp.sum(m(x) * cot_j),
        argnums=(0, 1),
    )
    _, (grads, grad_x) = vg(jax_mlp, x_jax)
    self._assert_allclose(grad_x, _to_np(x_pt_g.grad))
    for p in ("gate", "up", "down"):
      gw = getattr(hf_mlp, f"{p}_proj").weight.grad.numpy().T
      self._assert_allclose(getattr(grads, f"{p}_proj").kernel.value, gw)

    # Clamp saturation: large inputs forcing gate > 10 and |up| > 10
    x_lg = (torch.randn(2, 4, cfg.hidden_size) * 50.0).requires_grad_(True)
    hf_mlp.zero_grad()
    (hf_mlp(x_lg) * cot_pt).sum().backward()
    _, (_, grad_x_lg) = vg(jax_mlp, jnp.array(_to_np(x_lg)))
    self._assert_allclose(grad_x_lg, _to_np(x_lg.grad))

  def test_moe_forward_backward_and_router_bias(self):
    """Verifies forward/backward parity and non-Param router bias."""
    cfg = self._mini_cfg()
    hf_moe = hf_model.Glm5NextTextMoE(self._hf_cfg(cfg)).to(torch.float32)
    with torch.no_grad():
      for p in hf_moe.parameters():
        p.normal_(0, 0.02)
    jax_moe = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=nnx.Rngs(0))
    self._copy_moe(hf_moe, jax_moe, cfg)

    # 1. Non-Param invariant check
    self.assertIsInstance(
        jax_moe.gate.e_score_correction_bias,
        modeling_glm5_3_flash.Glm5RouterBias,
    )
    self.assertNotIsInstance(jax_moe.gate.e_score_correction_bias, nnx.Param)

    x_np = np.random.randn(2, 4, cfg.hidden_size).astype(np.float32)
    x_jax, x_pt = jnp.array(x_np), torch.from_numpy(x_np)
    self._assert_allclose(jax_moe(x_jax)[0], _to_np(hf_moe(x_pt)))

    cot_np = np.random.randn(*x_np.shape).astype(np.float32)
    cot_pt, cot_j = torch.from_numpy(cot_np), jnp.array(cot_np)
    x_pt_g = torch.from_numpy(x_np).requires_grad_(True)
    (hf_moe(x_pt_g) * cot_pt).sum().backward()

    vg = nnx.value_and_grad(
        lambda m, x: jnp.sum(m(x)[0] * cot_j),
        argnums=(0, 1),
    )
    _, (grads, grad_x) = vg(jax_moe, x_jax)
    self._assert_allclose(grad_x, _to_np(x_pt_g.grad))
    gw_g = _to_np(hf_moe.gate.weight.grad).T
    self._assert_allclose(grads.gate.weight.value, gw_g)
    for p in ("gate_up_proj", "down_proj"):
      if p == "gate_up_proj":
        exp_g = (
            _to_np(hf_moe.experts.gate_up_proj.grad)
            .transpose(0, 2, 1)
            .reshape(
                cfg.n_routed_experts,
                cfg.hidden_size,
                2,
                cfg.moe_intermediate_size,
            )
        )
      else:
        exp_g = _to_np(hf_moe.experts.down_proj.grad).transpose(0, 2, 1)
      self._assert_allclose(getattr(grads.experts, p).value, exp_g)
    self.assertFalse(hasattr(grads.gate, "e_score_correction_bias"))

    # 2. Router bias shifting expert selection
    bias_np = np.array([10.0, -10.0, 5.0, 0.0, -5.0, 2.0, 1.0, -1.0])
    jax_moe.gate.e_score_correction_bias.value = jnp.array(bias_np)
    hf_moe.gate.e_score_correction_bias.copy_(torch.from_numpy(bias_np))
    self._assert_allclose(jax_moe(x_jax)[0], _to_np(hf_moe(x_pt)))

  def test_moe_bfloat16_fp32_combine(self):
    """Verifies that bfloat16 Glm5MoE accumulates weighted combine in float32."""
    cfg = _tiny_glm5_cfg(
        n_routed_experts=8,
        num_experts_per_tok=5,
        compute_dtype="bfloat16",
        param_dtype="float32",
    )
    jax_moe = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.PRNGKey(42), (2, 4, cfg.hidden_size), dtype=jnp.bfloat16)
    out, (r_logits, topk_indices, _, _) = jax_moe(x)
    self.assertEqual(out.dtype, jnp.bfloat16)
    self.assertEqual(r_logits.dtype, jnp.float32)
    self.assertEqual(topk_indices.shape, (2, 4, cfg.num_experts_per_tok))
    self.assertTrue(jnp.all(jnp.isfinite(out)))
    self.assertGreater(float(jnp.max(jnp.abs(out))), 1e-4)

    c = cfg
    h_1 = jnp.ones((1, c.hidden_size), dtype=jnp.bfloat16)
    topk_idx_1 = jnp.arange(c.num_experts_per_tok, dtype=jnp.int32)[None, :]
    topk_weights_1 = jnp.array([[1.0] + [0.002] * (c.num_experts_per_tok - 1)], dtype=jnp.float32)

    gu_w = np.zeros(jax_moe.experts.gate_up_proj[...].shape, dtype=np.float32)
    gu_w[:, 0, 0, 0] = 1.0
    gu_w[:, 0, 1, 0] = float(1.0 + math.exp(-1.0))
    d_w = np.zeros(jax_moe.experts.down_proj[...].shape, dtype=np.float32)
    d_w[:, 0, :] = 1.0
    jax_moe.experts.gate_up_proj[...] = jnp.array(gu_w)
    jax_moe.experts.down_proj[...] = jnp.array(d_w)

    expert_outs_bf16 = jnp.ones((1, c.num_experts_per_tok, c.hidden_size), dtype=jnp.bfloat16)
    ref_fp32_combine = jnp.sum(
        expert_outs_bf16.astype(jnp.float32) * topk_weights_1[:, :, None],
        axis=1,
    ).astype(jnp.bfloat16)
    naive_bf16_combine = expert_outs_bf16[:, 0, :] * topk_weights_1[:, 0, None].astype(jnp.bfloat16)
    for k_i in range(1, c.num_experts_per_tok):
      naive_bf16_combine = (
          naive_bf16_combine + (expert_outs_bf16[:, k_i, :] * topk_weights_1[:, k_i, None].astype(jnp.bfloat16))
      ).astype(jnp.bfloat16)

    out_1 = jax_moe.experts(h_1, topk_idx_1, topk_weights_1)
    self.assertEqual(out_1.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out_1), np.asarray(ref_fp32_combine))
    self.assertFalse(np.array_equal(np.asarray(out_1), np.asarray(naive_bf16_combine)))

  def test_moe_grouped_routing_parity(self):
    """Verifies forward and backward parity for n_group=4, topk_group=2 with non-zero router bias."""
    cfg = _tiny_glm5_cfg(
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_group=4,
        topk_group=2,
        compute_dtype="float32",
    )
    hf_moe = hf_model.Glm5NextTextMoE(self._hf_cfg(cfg)).to(torch.float32)
    with torch.no_grad():
      for p in hf_moe.parameters():
        p.normal_(0, 0.02)
      bias_np = np.random.randn(16).astype(np.float32)
      hf_moe.gate.e_score_correction_bias.copy_(torch.from_numpy(bias_np))

    jax_moe = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=nnx.Rngs(0))
    self._copy_moe(hf_moe, jax_moe, cfg)

    x_np = np.random.randn(2, 4, cfg.hidden_size).astype(np.float32)
    x_jax, x_pt = jnp.array(x_np), torch.from_numpy(x_np)
    self._assert_allclose(jax_moe(x_jax)[0], _to_np(hf_moe(x_pt)), atol=1e-5)

    cot_np = np.random.randn(*x_np.shape).astype(np.float32)
    cot_pt, cot_j = torch.from_numpy(cot_np), jnp.array(cot_np)
    x_pt_g = torch.from_numpy(x_np).requires_grad_(True)
    (hf_moe(x_pt_g) * cot_pt).sum().backward()

    vg = nnx.value_and_grad(
        lambda m, x: jnp.sum(m(x)[0] * cot_j),
        argnums=(0, 1),
    )
    _, (grads, grad_x) = vg(jax_moe, x_jax)
    self._assert_allclose(grad_x, _to_np(x_pt_g.grad), atol=1e-5)
    self._assert_allclose(grads.gate.weight.value, _to_np(hf_moe.gate.weight.grad).T, atol=1e-5)

  def test_load_balancing_loss(self):
    """Verifies load balancing loss matching HF load_balancing_loss_func and differentiability."""
    b, s, e, k = 2, 4, 8, 2
    logits_np = [np.random.randn(b * s, e).astype(np.float32) for _ in range(2)]
    l_jax = tuple(jnp.array(x) for x in logits_np)
    mask = np.array([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=np.int32)

    for m in (None, mask):
      jax_m = None if m is None else jnp.array(m)
      loss_val = modeling_glm5_3_flash.compute_moe_load_balancing_loss(l_jax, e, k, attention_mask=jax_m)
      self.assertTrue(jnp.isfinite(loss_val))
      self.assertGreater(float(loss_val), 0.0)

      hf_loss = hf_model.load_balancing_loss_func(
          tuple(torch.from_numpy(x) for x in logits_np),
          num_experts=e,
          top_k=k,
          attention_mask=None if m is None else torch.from_numpy(m),
      )
      self._assert_allclose(loss_val, hf_loss.numpy(), atol=1e-5, rtol=1e-5)

    zero_mask = jnp.zeros((b, s), dtype=jnp.int32)
    zero_mask_loss = modeling_glm5_3_flash.compute_moe_load_balancing_loss(l_jax, e, k, attention_mask=zero_mask)
    self.assertTrue(np.isfinite(float(zero_mask_loss)))
    self.assertEqual(float(zero_mask_loss), 0.0)

    # Uniform routing test
    uniform_logits = jnp.zeros((e, e), dtype=jnp.float32)
    for r in range(e):
      for c_i in range(k):
        uniform_logits = uniform_logits.at[r, (r + c_i) % e].set(1e-3 * (k - c_i))
    uniform_loss = modeling_glm5_3_flash.compute_moe_load_balancing_loss((uniform_logits,), e, k)
    self.assertAlmostEqual(float(uniform_loss), float(k), places=3)

    # Differentiability check: verify loss produces non-zero gradients wrt logits
    g_lg = jax.grad(lambda lg: modeling_glm5_3_flash.compute_moe_load_balancing_loss((lg,), e, k))(l_jax[0])
    self.assertTrue(jnp.all(jnp.isfinite(g_lg)))
    self.assertGreater(float(jnp.max(jnp.abs(g_lg))), 1e-4)

    with self.assertRaisesRegex(ValueError, "non-empty"):
      modeling_glm5_3_flash.compute_moe_load_balancing_loss((), e, k)

  def test_moe_sharding_and_guards(self):
    """Verifies sharding metadata and dense einsum reference parity."""
    cfg = self._mini_cfg()
    mesh = m3_sharding.create_mesh(devices=jax.devices()[:1])
    shd = modeling_glm5_3_flash.Glm5Sharding(use_tp=True)
    with jax.sharding.set_mesh(mesh):
      moe = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=nnx.Rngs(0), sharding=shd)
    P, NS = jax.sharding.PartitionSpec, jax.sharding.NamedSharding
    exp = moe.experts
    self.assertEqual(exp.gate_up_proj.sharding, NS(mesh, P("expert", "fsdp", None, "tensor")))
    self.assertEqual(exp.down_proj.sharding, NS(mesh, P("expert", "tensor", "fsdp")))
    self.assertIsNotNone(moe.gate.weight.sharding)
    self.assertIsNotNone(moe.shared_experts.gate_proj.kernel.sharding)

    # Constructor guard: scoring_func
    with self.assertRaisesRegex(ValueError, "must be 'sigmoid'"):
      modeling_glm5_3_flash.Glm5TopkRouter(cfg.model_copy(update={"scoring_func": "softmax"}), rngs=nnx.Rngs(0))

    # Dense einsum reference parity for Glm5Experts
    exp_test = modeling_glm5_3_flash.Glm5Experts(cfg, rngs=nnx.Rngs(1))
    x_test = jax.random.normal(jax.random.PRNGKey(0), (4, cfg.hidden_size), dtype=jnp.float32)
    topk_idx = jnp.array([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=jnp.int32)
    topk_w = jax.nn.softmax(
        jax.random.normal(jax.random.PRNGKey(1), (4, 2), dtype=jnp.float32),
        axis=-1,
    )

    out_exp = exp_test(x_test, topk_idx, topk_w)

    # Compute dense reference
    gu_arr = exp_test.gate_up_proj.value
    d_arr = exp_test.down_proj.value
    ref_out = np.zeros((4, cfg.hidden_size), dtype=np.float32)
    for n in range(4):
      for k_i in range(2):
        e_idx = int(topk_idx[n, k_i])
        w_gu = gu_arr[e_idx]  # [H, 2, I]
        gu_val = np.einsum("h,hti->ti", np.array(x_test[n]), np.array(w_gu))
        gate = np.minimum(gu_val[0], cfg.swiglu_limit)
        up = np.clip(gu_val[1], -cfg.swiglu_limit, cfg.swiglu_limit)
        act = (gate / (1.0 + np.exp(-gate))) * up  # silu(gate) * up
        w_d = d_arr[e_idx]  # [I, H]
        out_k = np.einsum("i,ih->h", act, np.array(w_d))
        ref_out[n] += float(topk_w[n, k_i]) * out_k
    self._assert_allclose(out_exp, ref_out, atol=1e-5)

  def test_ep_sharding_guard(self):
    """Verifies ep>1 construction-time and runtime guards when MoEConfig.kernel='dense'."""
    if len(jax.devices()) < 4:
      if "TEST_SRCDIR" in os.environ:
        self.fail("Expected >= 4 JAX devices under Blaze XLA_FLAGS, got" f" {len(jax.devices())}")
      self.skipTest(f"Requires >= 4 JAX devices, got {len(jax.devices())}")
    cfg = self._mini_cfg()
    dense_moe = MoEConfig(kernel="dense")
    mesh_ep4 = m3_sharding.create_mesh(ici={"expert": 4}, devices=jax.devices()[:4])
    shd_ep4 = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh_ep4)

    # 1. Verify Glm5MoE constructor raises NotImplementedError when kernel="dense"
    with self.assertRaisesRegex(NotImplementedError, "expert parallelism"):
      modeling_glm5_3_flash.Glm5MoE(cfg, sharding=shd_ep4, rngs=nnx.Rngs(0), moe=dense_moe)

    # 2. Verify Glm5Experts constructor raises NotImplementedError when kernel="dense"
    with self.assertRaisesRegex(NotImplementedError, "expert parallelism"):
      modeling_glm5_3_flash.Glm5Experts(cfg, sharding=shd_ep4, rngs=nnx.Rngs(0), moe=dense_moe)

    # 3. Construct Glm5Experts without sharding (kernel="dense") and place x on mesh_ep4
    exp_guard = modeling_glm5_3_flash.Glm5Experts(cfg, rngs=nnx.Rngs(0), moe=dense_moe)
    x_test = jax.random.normal(jax.random.PRNGKey(0), (4, cfg.hidden_size), dtype=jnp.float32)
    topk_idx = jnp.array([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=jnp.int32)
    topk_w = jax.nn.softmax(
        jax.random.normal(jax.random.PRNGKey(1), (4, 2), dtype=jnp.float32),
        axis=-1,
    )
    x_ep4 = jax.device_put(
        x_test,
        jax.sharding.NamedSharding(mesh_ep4, jax.sharding.PartitionSpec("expert", None)),
    )
    with self.assertRaisesRegex(NotImplementedError, "requires shard_map EP dispatch"):
      jax.jit(lambda m, inp, idx, w: m(inp, idx, w))(exp_guard, x_ep4, topk_idx, topk_w)

  def test_sparse_matmul_false_executes_dense_without_ragged_dot(self):
    """Verifies `MoEConfig(kernel='dense')` runs dense MoE execution (`0` `ragged-dot` ops) with SwiGLU clamp parity."""
    cfg_dense = self._mini_cfg().model_copy(update={"swiglu_limit": 0.25})
    cfg_unclamped = cfg_dense.model_copy(update={"swiglu_limit": 100.0})
    exp_dense = modeling_glm5_3_flash.Glm5Experts(cfg_dense, rngs=nnx.Rngs(13), moe=MoEConfig(kernel="dense"))
    exp_rdot = modeling_glm5_3_flash.Glm5Experts(cfg_dense, rngs=nnx.Rngs(13), moe=MoEConfig(kernel="ragged_dot"))
    exp_unclamped = modeling_glm5_3_flash.Glm5Experts(cfg_unclamped, rngs=nnx.Rngs(13), moe=MoEConfig(kernel="dense"))
    exp_dense.gate_up_proj.set_value(exp_dense.gate_up_proj.get_value() * 20.0)
    exp_rdot.gate_up_proj.set_value(exp_dense.gate_up_proj.get_value())
    exp_unclamped.gate_up_proj.set_value(exp_dense.gate_up_proj.get_value())
    exp_rdot.down_proj.set_value(exp_dense.down_proj.get_value())
    exp_unclamped.down_proj.set_value(exp_dense.down_proj.get_value())
    self.assertEqual(exp_dense.executor.kind, "dense")
    self.assertEqual(exp_rdot.executor.kind, "ragged_dot")

    for shape, idx, w in [
        (
            (6, cfg_dense.hidden_size),
            jnp.array([[0, 2], [1, -1], [2, 0], [3, 1], [4, 5], [6, -1]], dtype=jnp.int32),
            jnp.array([[0.6, 0.4], [1.0, 0.8], [0.5, 0.5], [0.7, 0.3], [0.2, 0.8], [0.9, 0.5]], dtype=jnp.float32),
        ),
        (
            (2, 3, cfg_dense.hidden_size),
            jnp.array([[[0, 2], [1, -1], [2, 0]], [[3, 1], [4, 5], [6, -1]]], dtype=jnp.int32),
            jnp.array(
                [[[0.6, 0.4], [1.0, 0.8], [0.5, 0.5]], [[0.7, 0.3], [0.2, 0.8], [0.9, 0.5]]],
                dtype=jnp.float32,
            ),
        ),
    ]:
      x = jax.random.normal(jax.random.PRNGKey(17), shape, dtype=jnp.float32)
      cot = jax.random.normal(jax.random.PRNGKey(19), shape, dtype=jnp.float32)

      @nnx.jit
      def _step(mod, x_in, idx_in=idx, w_in=w, cot_in=cot):
        def _loss(m, inp):
          y = m(inp, idx_in, w_in)
          return jnp.sum(y * cot_in), y

        (_, y_out), (gmod, gx) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(mod, x_in)
        return y_out, gmod, gx

      # Positive control on the jaxpr: CPU lowering decomposes `ragged_dot` into masked dots before HLO.
      self.assertIn("ragged_dot", _grad_jaxpr_text(exp_rdot, x, cot, idx, w))
      self.assertNotIn("ragged_dot", _grad_jaxpr_text(exp_dense, x, cot, idx, w))
      self.assertNotIn("ragged-dot", _step.lower(exp_dense, x).compile().as_text())

      y_dense, gmod_dense, gx_dense = _step(exp_dense, x)
      y_rdot, gmod_rdot, gx_rdot = _step(exp_rdot, x)
      y_unclamped, _, _ = _step(exp_unclamped, x)
      self._assert_allclose(y_dense, y_rdot, atol=1e-5)
      self._assert_allclose(gx_dense, gx_rdot, atol=1e-5)
      self._assert_allclose(gmod_dense.gate_up_proj.get_value(), gmod_rdot.gate_up_proj.get_value(), atol=1e-5)
      self._assert_allclose(gmod_dense.down_proj.get_value(), gmod_rdot.down_proj.get_value(), atol=1e-5)
      # Negative control: `swiglu_limit` clamping is active on the dense path.
      self.assertGreater(float(np.max(np.abs(np.asarray(y_dense) - np.asarray(y_unclamped)))), 1e-2)

  def test_multidevice_sparse_matmul_false_tp_fsdp_dense(self):
    """Verifies multi-device TP/FSDP (`ep_size == 1`) `MoEConfig(kernel='dense')` runs dense without `ragged-dot`."""
    if len(jax.devices()) < 4:
      if "TEST_SRCDIR" in os.environ:
        self.fail("Expected >= 4 JAX devices under Blaze XLA_FLAGS, got" f" {len(jax.devices())}")
      self.skipTest(f"Requires >= 4 JAX devices, got {len(jax.devices())}")
    cfg_dense = self._mini_cfg()
    dense_moe = MoEConfig(kernel="dense")
    exp_ref = modeling_glm5_3_flash.Glm5Experts(cfg_dense, rngs=nnx.Rngs(29), moe=dense_moe)
    x = jax.random.normal(jax.random.PRNGKey(31), (4, 2, cfg_dense.hidden_size), dtype=jnp.float32)
    idx = jnp.array(
        [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[1, 3], [5, 7]], [[0, 4], [2, -1]]],
        dtype=jnp.int32,
    )
    w = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(37), (4, 2, 2), dtype=jnp.float32), axis=-1)
    cot = jax.random.normal(jax.random.PRNGKey(41), x.shape, dtype=jnp.float32)

    @nnx.jit
    def _step(mod, x_in):
      def _loss(m, inp):
        y = m(inp, idx, w)
        return jnp.sum(y * cot), y

      (_, y_out), (gmod, gx) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(mod, x_in)
      return y_out, gmod, gx

    y_ref, gmod_ref, gx_ref = _step(exp_ref, x)

    mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4])
    shd = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh)
    with jax.sharding.set_mesh(mesh):
      exp_dist = modeling_glm5_3_flash.Glm5Experts(cfg_dense, sharding=shd, rngs=nnx.Rngs(29), moe=dense_moe)
      exp_dist.gate_up_proj.set_value(
          jax.device_put(exp_ref.gate_up_proj.get_value(), exp_dist.gate_up_proj.get_value().sharding)
      )
      exp_dist.down_proj.set_value(jax.device_put(exp_ref.down_proj.get_value(), exp_dist.down_proj.get_value().sharding))
      x_shd = jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None)))
      hlo_dist = _step.lower(exp_dist, x_shd).compile().as_text()
      self.assertNotIn("ragged-dot", hlo_dist)
      y_dist, gmod_dist, gx_dist = _step(exp_dist, x_shd)

    self._assert_allclose(y_dist, y_ref, atol=1e-5)
    self._assert_allclose(gx_dist, gx_ref, atol=1e-5)
    self._assert_allclose(gmod_dist.gate_up_proj.get_value(), gmod_ref.gate_up_proj.get_value(), atol=1e-5)
    self._assert_allclose(gmod_dist.down_proj.get_value(), gmod_ref.down_proj.get_value(), atol=1e-5)

    # Inferred-mesh call outside `set_mesh` also executes dense without `ragged-dot`.
    hlo_inf = nnx.jit(lambda m, inp: m(inp, idx, w)).lower(exp_ref, x_shd).compile().as_text()
    self.assertNotIn("ragged-dot", hlo_inf)
    y_inf = nnx.jit(lambda m, inp: m(inp, idx, w))(exp_ref, x_shd)
    self._assert_allclose(y_inf, y_ref, atol=1e-5)

  def test_experts_tp_sharding_no_weight_all_gather(self):
    """Verifies that TP sharding on Glm5Experts does not all-gather full expert weights."""
    # pylint: disable=too-many-function-args
    if len(jax.devices()) < 4:
      if "TEST_SRCDIR" in os.environ:
        self.fail("Expected >= 4 JAX devices under Blaze XLA_FLAGS, got" f" {len(jax.devices())}")
      self.skipTest(f"Requires >= 4 JAX devices, got {len(jax.devices())}")
    cfg = self._mini_cfg()

    devices = jax.devices()[:4]
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(1, 2, 2, 1),
        ("data", "fsdp", "tensor", "expert"),
    )

    def _require_mesh_devices(m: jax.sharding.Mesh) -> None:
      if len(jax.devices()) < m.size:
        raise RuntimeError(f"Require at least {m.size} devices")

    _require_mesh_devices(mesh)

    # Positive control (F61 / E83): prove the mesh.size RuntimeError guard is reachable when jax.devices() < mesh.size.
    # Mock jax.devices around only this single call per crew_coder_standards.md.
    with mock.patch.object(jax, "devices", return_value=devices[:2]):
      with self.assertRaisesRegex(RuntimeError, "Require at least 4 devices"):
        _require_mesh_devices(mesh)

    def _check_no_expert_weight_all_gather(
        hlo_text: str,
        forbidden_shapes: tuple[str, ...],
    ) -> None:
      violations = []
      for line in hlo_text.splitlines():
        if "all-gather" in line:
          compact = line.replace(" ", "")
          for shape in forbidden_shapes:
            if shape in compact:
              violations.append((shape, line.strip()))
      if violations:
        raise AssertionError(f"Detected prohibited expert weight all-gather in HLO: {violations}")

    # Positive Controls: Synthetic Negative and Positive
    synthetic_hlo_fail = "%all-gather.1 = f32[8,64,32] all-gather(%x), dimensions={2}"
    with self.assertRaisesRegex(AssertionError, "8,64,32"):
      _check_no_expert_weight_all_gather(synthetic_hlo_fail, ("8,64,32",))

    synthetic_hlo_fail_slice = "%all-gather.2 = f32[8,32,32] all-gather(%x), dimensions={2}"
    with self.assertRaisesRegex(AssertionError, "8,32,32"):
      _check_no_expert_weight_all_gather(synthetic_hlo_fail_slice, ("8,32,32",))

    synthetic_hlo_pass = "%reshape.1 = f32[8,64,32] reshape(%x)"
    _check_no_expert_weight_all_gather(synthetic_hlo_pass, ("8,64,32",))

    shd = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh)

    rngs_ref = nnx.Rngs(42)
    moe_ref = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=rngs_ref)

    with jax.sharding.set_mesh(mesh):
      rngs_shd = nnx.Rngs(42)
      moe_shd = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=rngs_shd, sharding=shd)

    # Sync weights to exact match
    state_ref = nnx.state(moe_ref)
    state_shd = nnx.state(moe_shd)
    for r_var, s_var in zip(
        jax.tree.leaves(state_ref, is_leaf=lambda x: isinstance(x, nnx.Variable)),
        jax.tree.leaves(state_shd, is_leaf=lambda x: isinstance(x, nnx.Variable)),
        strict=True,
    ):
      s_var.value = jax.device_put(r_var.value, s_var.value.sharding)

    experts = moe_shd.experts
    # Check that gate_up_proj shards axis -1 across "tensor"
    self.assertEqual(experts.gate_up_proj.value.sharding.spec[-1], "tensor")
    local_shape = experts.gate_up_proj.value.addressable_shards[0].data.shape
    self.assertEqual(local_shape[-1], 16)
    self.assertEqual(local_shape[0], 8)
    self.assertEqual(local_shape[2], 2)

    # Verify numerical parity of Glm5MoE output against unsharded reference
    b, s, h = 2, 4, cfg.hidden_size
    x = jax.random.normal(jax.random.PRNGKey(0), (b, s, h), dtype=jnp.float32)
    out_ref, _ = moe_ref(x)

    x_sharded = jax.device_put(
        x,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "fsdp", None)),
    )
    out_shd, _ = jax.jit(moe_shd)(x_sharded)
    np.testing.assert_allclose(np.array(out_shd), np.array(out_ref), rtol=1e-5, atol=1e-5)

    # Derive forbidden shapes dynamically from each expert weight
    def _derive_forbidden_shapes(weight_var: nnx.Variable) -> set[str]:
      g_shape = tuple(weight_var.value.shape)
      s_shape = tuple(weight_var.value.addressable_shards[0].data.shape)
      axes_choices = []
      for g, s in zip(g_shape, s_shape):
        if g == s:
          axes_choices.append([g])
        else:
          axes_choices.append([s, g])
      shapes = set()
      for comb in itertools.product(*axes_choices):
        if comb != s_shape:
          shapes.add(",".join(str(d) for d in comb))
      return shapes

    forbidden_shapes = tuple(
        sorted(_derive_forbidden_shapes(experts.gate_up_proj) | _derive_forbidden_shapes(experts.down_proj))
    )

    # Lower and compile experts with module passed as explicit jit argument
    h_flat = x_sharded.reshape(-1, h)
    _, topk_weights, topk_indices, _ = moe_shd.gate(h_flat)

    def _experts_hlo(experts_mod: Any) -> str:
      graphdef, state = nnx.split(experts_mod)

      @jax.jit
      def _call(st, inp, idx, w):
        mod = nnx.merge(graphdef, st)
        return mod(inp, idx, w)

      lowered = _call.lower(state, h_flat, topk_indices, topk_weights)
      return lowered.compile().as_text()

    # Real compilation check: no forbidden shapes present
    real_hlo = _experts_hlo(experts)
    _check_no_expert_weight_all_gather(real_hlo, forbidden_shapes)

    # Regressed positive control using the exact same _experts_hlo helper
    class _RegressedGlm5Experts(modeling_glm5_3_flash.Glm5Experts):

      def __call__(self, hidden_states, topk_indices, topk_weights):
        gathered_gate_up = jax.lax.with_sharding_constraint(
            self.gate_up_proj.value,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        )
        self.gate_up_proj.value = gathered_gate_up
        return super().__call__(hidden_states, topk_indices, topk_weights)

    with jax.sharding.set_mesh(mesh):
      regressed_experts = _RegressedGlm5Experts(cfg, sharding=shd, rngs=nnx.Rngs(42))
    reg_state = nnx.state(regressed_experts)
    exp_state = nnx.state(experts)
    for r_var, e_var in zip(
        jax.tree.leaves(reg_state, is_leaf=lambda x: isinstance(x, nnx.Variable)),
        jax.tree.leaves(exp_state, is_leaf=lambda x: isinstance(x, nnx.Variable)),
        strict=True,
    ):
      r_var.value = jax.device_put(e_var.value, r_var.value.sharding)

    ctrl_hlo = _experts_hlo(regressed_experts)
    self.assertIn("all-gather", ctrl_hlo)
    with self.assertRaises(AssertionError):
      _check_no_expert_weight_all_gather(ctrl_hlo, forbidden_shapes)

  def test_router_param_dtype_independent_of_weight_dtype(self):
    """Verifies router parameters stay float32 when param_dtype is bfloat16."""
    cfg = _tiny_glm5_cfg(
        n_routed_experts=8,
        compute_dtype="bfloat16",
        param_dtype="bfloat16",
    )
    moe = modeling_glm5_3_flash.Glm5MoE(cfg, rngs=nnx.Rngs(0))
    self.assertEqual(moe.gate.weight[...].dtype, jnp.float32)
    self.assertEqual(moe.gate.e_score_correction_bias[...].dtype, jnp.float32)
    self.assertEqual(moe.experts.gate_up_proj[...].dtype, jnp.bfloat16)
    self.assertEqual(moe.experts.down_proj[...].dtype, jnp.bfloat16)
    self.assertEqual(moe.shared_experts.gate_proj.kernel[...].dtype, jnp.bfloat16)
    self.assertEqual(moe.shared_experts.up_proj.kernel[...].dtype, jnp.bfloat16)
    self.assertEqual(moe.shared_experts.down_proj.kernel[...].dtype, jnp.bfloat16)


class Glm5MoeTokamaxExecutionTest(absltest.TestCase):
  """Torch-free single-device and multi-device TP/EP parity tests for Glm5Experts on MoEExecutor."""

  def setUp(self):
    super().setUp()
    self.enter_context(nnx.use_eager_sharding(True))

  def _sync_nnx_vars(self, src_mod: Any, dst_mod: Any) -> None:
    src_leaves = jax.tree.leaves(nnx.state(src_mod), is_leaf=lambda x: isinstance(x, nnx.Variable))
    dst_leaves = jax.tree.leaves(nnx.state(dst_mod), is_leaf=lambda x: isinstance(x, nnx.Variable))
    for s_var, d_var in zip(src_leaves, dst_leaves, strict=True):
      shd = getattr(d_var.get_value(), "sharding", None)
      d_var.set_value(jax.device_put(s_var.get_value(), shd) if shd is not None else jnp.asarray(s_var.get_value()))

  def test_single_device_and_small_token_tokamax_forward_and_vjp_parity(self):
    cfg = _tiny_glm5_cfg(
        n_routed_experts=8,
        compute_dtype="float32",
        param_dtype="float32",
    )
    exp_ref = modeling_glm5_3_flash.Glm5Experts(cfg, rngs=nnx.Rngs(7), moe=MoEConfig(kernel="dense"))
    with m3_sharding.allow_unsharded_construction():
      exp_tok = modeling_glm5_3_flash.Glm5Experts(
          cfg, rngs=nnx.Rngs(7), sharding=modeling_glm5_3_flash.Glm5Sharding(ep_size=2)
      )
    self._sync_nnx_vars(exp_ref, exp_tok)

    # Small token count (6 tokens * top_k=2 -> M=12 < 128) + sentinel -1 unassigned slot (F6, F8).
    x = jax.random.normal(jax.random.PRNGKey(11), (6, 64), dtype=jnp.float32)
    idx = jnp.array([[0, 1], [2, -1], [4, 5], [1, 3], [6, 7], [0, -1]], dtype=jnp.int32)
    w = jnp.array(
        [[0.6, 0.4], [1.0, 0.9], [0.5, 0.5], [0.7, 0.3], [0.2, 0.8], [1.0, 0.5]],
        dtype=jnp.float32,
    )
    cot = jax.random.normal(jax.random.PRNGKey(12), x.shape, dtype=jnp.float32)

    out_ref = exp_ref(x, idx, w)
    out_tok = exp_tok(x, idx, w)
    np.testing.assert_allclose(np.asarray(out_tok), np.asarray(out_ref), rtol=1e-5, atol=1e-5)

    def _loss(mod, x_in):
      return jnp.sum(mod(x_in, idx, w) * cot)

    _, (gmod_ref, gx_ref) = nnx.value_and_grad(_loss, argnums=(0, 1))(exp_ref, x)
    _, (gmod_tok, gx_tok) = nnx.value_and_grad(_loss, argnums=(0, 1))(exp_tok, x)
    np.testing.assert_allclose(np.asarray(gx_tok), np.asarray(gx_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(gmod_tok.gate_up_proj.get_value()),
        np.asarray(gmod_ref.gate_up_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(gmod_tok.down_proj.get_value()),
        np.asarray(gmod_ref.down_proj.get_value()),
        rtol=1e-5,
        atol=1e-5,
    )

    # Negative control: perturbing gate_up_proj must break output parity.
    with m3_sharding.allow_unsharded_construction():
      exp_bad = modeling_glm5_3_flash.Glm5Experts(
          cfg, rngs=nnx.Rngs(7), sharding=modeling_glm5_3_flash.Glm5Sharding(ep_size=2)
      )
    self._sync_nnx_vars(exp_ref, exp_bad)
    exp_bad.gate_up_proj.set_value(exp_bad.gate_up_proj.get_value() + 2.0)
    self.assertGreater(float(jnp.max(jnp.abs(exp_bad(x, idx, w) - out_ref))), 1e-3)

  def test_multidevice_tp_and_ep_tokamax_execution_and_no_weight_all_gather(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest(f"Requires >= 4 devices; got {len(devices)}")

    cfg_tok = _tiny_glm5_cfg(
        n_routed_experts=8,
        compute_dtype="float32",
        param_dtype="float32",
    )
    dense_moe = MoEConfig(kernel="dense")
    moe_ref = modeling_glm5_3_flash.Glm5MoE(cfg_tok, rngs=nnx.Rngs(19), moe=dense_moe)

    x = jax.random.normal(jax.random.PRNGKey(23), (4, 4, 64), dtype=jnp.float32)
    cot = jax.random.normal(jax.random.PRNGKey(29), x.shape, dtype=jnp.float32)
    x_dec = jax.random.normal(jax.random.PRNGKey(31), (1, 1, 64), dtype=jnp.float32)

    @nnx.jit
    def _ref_step(m, inp, c):
      def _l(mod, z):
        y, _ = mod(z)
        return jnp.sum(y * c), y

      (loss_v, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
      return loss_v, y_v, gmod_v, dx_v

    _, out_ref, ref_gmod, ref_dx = _ref_step(moe_ref, x, cot)
    ref_gmod_flat = list(nnx.to_flat_state(ref_gmod))
    out_dec_ref, _ = nnx.jit(lambda m, inp: m(inp))(moe_ref, x_dec)

    # Verify ep_size > 1 still raises NotImplementedError when kernel="dense".
    mesh_ep = m3_sharding.create_mesh(ici={"expert": 4}, devices=devices[:4])
    shd_ep = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh_ep)
    with self.assertRaisesRegex(NotImplementedError, "expert=1"):
      with jax.sharding.set_mesh(mesh_ep):
        modeling_glm5_3_flash.Glm5MoE(cfg_tok, rngs=nnx.Rngs(19), sharding=shd_ep, moe=dense_moe)

    full_expert_ag_re = rf"f32\[{cfg_tok.n_routed_experts},[0-9,]+\].*all-gather(?:-start)?\("
    h_dim = cfg_tok.hidden_size
    i_dim = cfg_tok.moe_intermediate_size
    local_expert_wt_ag_re = (
        rf"f32\[[0-9]+,{h_dim},2,{i_dim}\].*all-gather(?:-start)?\(|"
        rf"f32\[[0-9]+,{i_dim},{h_dim}\].*all-gather(?:-start)?\("
    )

    for ici in (
        {"tensor": 2},
        {"fsdp": 2, "tensor": 2},
        {"fsdp": 2, "expert": 2},
        {"expert": 4},
        {"expert": 2, "tensor": 2},
    ):
      n_dev = 1
      for v in ici.values():
        n_dev *= v
      mesh = m3_sharding.create_mesh(ici=ici, devices=devices[:n_dev])
      shd = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh)
      with jax.sharding.set_mesh(mesh):
        moe_tok = modeling_glm5_3_flash.Glm5MoE(cfg_tok, rngs=nnx.Rngs(19), sharding=shd)
        self._sync_nnx_vars(moe_ref, moe_tok)
        x_shd = jax.device_put(
            x,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None)),
        )
        cot_shd = jax.device_put(cot, x_shd.sharding)

        @nnx.jit
        def _step(m, inp, c):
          def _l(mod, z):
            y, _ = mod(z)
            return jnp.sum(y * c), y

          (loss_v, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
          return loss_v, y_v, gmod_v, dx_v

        hlo = _step.lower(moe_tok, x_shd, cot_shd).compile().as_text()
        full_expert_ag = re.findall(full_expert_ag_re, hlo)
        self.assertEmpty(
            full_expert_ag,
            msg=f"Found forbidden full-expert weight all-gather on ici={ici}: {full_expert_ag}",
        )
        if ici.get("fsdp", 1) == 1:
          expert_wt_ag = re.findall(local_expert_wt_ag_re, hlo)
          self.assertEmpty(
              expert_wt_ag,
              msg=f"Expected zero expert-weight all-gather when fsdp=1 on ici={ici}; got {expert_wt_ag}",
          )

        if ici == {"expert": 2, "tensor": 2}:
          replicated_s = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None, None))
          hlo_pos = (
              jax.jit(lambda v, s=replicated_s: jax.lax.with_sharding_constraint(v, s))
              .lower(moe_tok.experts.gate_up_proj.get_value())
              .compile()
              .as_text()
          )
          self.assertNotEmpty(
              re.findall(full_expert_ag_re, hlo_pos),
              msg=f"Positive control failed: expected full-expert all-gather in HLO; got: {hlo_pos}",
          )

        _, out_tok, gmod_tok, dx_tok = _step(moe_tok, x_shd, cot_shd)
        np.testing.assert_allclose(np.asarray(out_tok), np.asarray(out_ref), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(dx_tok), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
        tok_gmod_flat = list(nnx.to_flat_state(gmod_tok))
        self.assertLen(tok_gmod_flat, len(ref_gmod_flat))
        for (p_ref, g_ref), (p_tok, g_tok) in zip(ref_gmod_flat, tok_gmod_flat):
          self.assertEqual(p_tok, p_ref)
          np.testing.assert_allclose(
              np.asarray(g_tok),
              np.asarray(g_ref),
              rtol=1e-4,
              atol=1e-4,
              err_msg=f"Param grad mismatch for {p_tok} on ici={ici}",
          )

        if ici == {"fsdp": 2, "expert": 2}:
          x_dec_shd = jax.device_put(
              x_dec, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None))
          )
          out_dec_tok, _ = nnx.jit(lambda m, inp: m(inp))(moe_tok, x_dec_shd)
          np.testing.assert_allclose(np.asarray(out_dec_tok), np.asarray(out_dec_ref), rtol=1e-4, atol=1e-4)

  def test_router_bias_and_full_model_eager_sharding_survive_nnx_wrappers_import(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    import flax  # pylint: disable=import-outside-toplevel

    prev_always_shard = flax.config.flax_always_shard_variable
    self.addCleanup(flax.config.update, "flax_always_shard_variable", prev_always_shard)
    import maxtext.layers.nnx_wrappers as _nnx_wrappers  # pylint: disable=import-outside-toplevel,unused-import
    from maxtext.m3 import models as m3_models  # pylint: disable=import-outside-toplevel

    del _nnx_wrappers
    mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4])
    shd = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh)
    cfg = _tiny_glm5_cfg(
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        q_lora_rank=32,
        index_n_heads=4,
        index_kpool=4,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        num_hidden_layers=7,
        first_k_dense_replace=3,
        num_nextn_predict_layers=1,
    )
    with jax.sharding.set_mesh(mesh):
      router = modeling_glm5_3_flash.Glm5TopkRouter(cfg, rngs=nnx.Rngs(0), sharding=shd)
      self.assertTrue(router.weight.get_metadata().get("eager_sharding"))
      self.assertTrue(router.e_score_correction_bias.get_metadata().get("eager_sharding"))
      self.assertEqual(router.weight[...].sharding.spec, jax.sharding.PartitionSpec("fsdp", None))
      self.assertIsInstance(router.e_score_correction_bias[...].sharding, jax.sharding.NamedSharding)
      self.assertEqual(router.e_score_correction_bias[...].sharding.spec, jax.sharding.PartitionSpec(None))

    model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(1), scan_layers=False)
    unsharded_non_trivial = []
    sharded_count = 0
    for path, var in nnx.iter_graph(model):
      if isinstance(var, nnx.Variable):
        out_sh = var.get_metadata().get("out_sharding")
        self.assertIsNotNone(out_sh, msg=f"Missing out_sharding metadata at {path}")
        if any(axis is not None for axis in out_sh):
          arr_spec = getattr(var[...].sharding, "spec", None)
          if arr_spec == jax.sharding.PartitionSpec():
            unsharded_non_trivial.append((path, out_sh, arr_spec))
          else:
            sharded_count += 1
    self.assertEmpty(unsharded_non_trivial)
    self.assertGreater(sharded_count, 50)

  def test_full_glm5_model_ep2_parity_and_ep1_executor_options(self):
    """Verifies full Glm5Model under fsdp=2, expert=2 and EP=1 MoEExecutor capacity/buffer options."""
    from maxtext.m3 import models as m3_models  # pylint: disable=import-outside-toplevel
    from maxtext.m3.core import moe as m3_moe  # pylint: disable=import-outside-toplevel

    # (a) EP=1 Glm5Experts honors capacity_factor and ragged_buffer_factor via MoEExecutor.
    cfg_cap = _tiny_glm5_cfg(
        hidden_size=32,
        moe_intermediate_size=16,
        compute_dtype="float32",
        param_dtype="float32",
    )
    moe_cap = MoEConfig(kernel="gmm_v2", capacity_factor=0.5)
    moe_cap_dense = MoEConfig(kernel="dense", capacity_factor=0.5)
    exp_cap = modeling_glm5_3_flash.Glm5Experts(cfg_cap, rngs=nnx.Rngs(7), moe=moe_cap)
    exp_cap_dense = modeling_glm5_3_flash.Glm5Experts(cfg_cap, rngs=nnx.Rngs(7), moe=moe_cap_dense)
    self._sync_nnx_vars(exp_cap_dense, exp_cap)
    x_skew = jax.random.normal(jax.random.PRNGKey(11), (4, 2, 32), dtype=jnp.float32)
    idx_skew = jnp.zeros((4, 2, 2), dtype=jnp.int32)  # All 16 slots target expert 0 -> cap=2 drops 14 slots!
    w_skew = jnp.full((4, 2, 2), 0.5, dtype=jnp.float32)
    out_cap = exp_cap(x_skew, idx_skew, w_skew)
    out_cap_ref = exp_cap_dense(x_skew, idx_skew, w_skew)
    np.testing.assert_allclose(np.asarray(out_cap), np.asarray(out_cap_ref), rtol=1e-5, atol=1e-5)

    exp_unbounded = modeling_glm5_3_flash.Glm5Experts(cfg_cap, rngs=nnx.Rngs(7))
    self._sync_nnx_vars(exp_cap_dense, exp_unbounded)
    self.assertGreater(float(jnp.max(jnp.abs(out_cap - exp_unbounded(x_skew, idx_skew, w_skew)))), 1e-3)

    exp_rbf = modeling_glm5_3_flash.Glm5Experts(
        cfg_cap, rngs=nnx.Rngs(7), moe=MoEConfig(kernel="gmm_v2", ragged_buffer_factor=0.25)
    )
    self._sync_nnx_vars(exp_cap_dense, exp_rbf)
    out_rbf = exp_rbf(x_skew, idx_skew, w_skew)
    ref_rbf = m3_moe.grouped_unsharded_fused(
        x_skew,
        w_skew,
        idx_skew,
        exp_rbf.gate_up_proj[...],
        exp_rbf.down_proj[...],
        executor=exp_rbf.executor,
        swiglu_limit=exp_rbf.swiglu_limit,
    )
    np.testing.assert_allclose(np.asarray(out_rbf), np.asarray(ref_rbf), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(out_rbf - exp_unbounded(x_skew, idx_skew, w_skew)))), 1e-3)

    # (b) Full Glm5Model forward + backward parity & zero expert weight all-gather on fsdp=2, expert=2.
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    cfg_m = _tiny_glm5_cfg(
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        q_lora_rank=32,
        index_n_heads=4,
        index_topk=4,
        index_kpool=4,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        num_hidden_layers=7,
        first_k_dense_replace=3,
        num_nextn_predict_layers=1,
        compute_dtype="float32",
        param_dtype="float32",
    )
    devs = jax.devices()
    mesh_1 = m3_sharding.create_mesh(ici={"fsdp": 1}, devices=devs[:1])
    mesh_ep = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devs[:4])
    model_ref = m3_models.create_model(cfg_m, mesh_1, rngs=nnx.Rngs(3), scan_layers=False)
    model_ep = m3_models.create_model(cfg_m, mesh_ep, rngs=nnx.Rngs(3), scan_layers=False)
    self._sync_nnx_vars(model_ref, model_ep)

    toks = jax.random.randint(jax.random.PRNGKey(5), (4, 8), 0, cfg_m.vocab_size, dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (4, 8))
    seg = jnp.ones((4, 8), dtype=jnp.int32)
    cot_logits = jax.random.normal(jax.random.PRNGKey(9), (4, 8, cfg_m.vocab_size), dtype=jnp.float32)

    @nnx.jit
    def _model_step(m, t, p, s, c):
      def _l(mod):
        logits = mod(t, p, s).logits
        return jnp.mean(logits * c), logits

      (loss_v, logits_v), gmod_v = nnx.value_and_grad(_l, has_aux=True)(m)
      return loss_v, logits_v, gmod_v

    with jax.sharding.set_mesh(mesh_1):
      loss_ref, logits_ref, gmod_ref = _model_step(model_ref, toks, pos, seg, cot_logits)
    with jax.sharding.set_mesh(mesh_ep):
      tok_shd = jax.sharding.NamedSharding(mesh_ep, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None))
      cot_shd = jax.sharding.NamedSharding(mesh_ep, jax.sharding.PartitionSpec(("data", "fsdp", "expert"), None, None))
      t_ep = jax.device_put(toks, tok_shd)
      p_ep = jax.device_put(pos, tok_shd)
      s_ep = jax.device_put(seg, tok_shd)
      c_ep = jax.device_put(cot_logits, cot_shd)
      hlo_ep = _model_step.lower(model_ep, t_ep, p_ep, s_ep, c_ep).compile().as_text()
      full_ag = re.findall(rf"f32\[{cfg_m.n_routed_experts},[0-9,]+\].*all-gather(?:-start)?\(", hlo_ep)
      self.assertEmpty(full_ag, msg=f"Forbidden full-expert all-gather in Glm5Model EP=2 HLO: {full_ag}")
      loss_ep, logits_ep, gmod_ep = _model_step(model_ep, t_ep, p_ep, s_ep, c_ep)

    np.testing.assert_allclose(np.asarray(loss_ep), np.asarray(loss_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(logits_ep), np.asarray(logits_ref), rtol=1e-4, atol=1e-4)
    for (p_r, g_r), (p_e, g_e) in zip(nnx.to_flat_state(gmod_ref), nnx.to_flat_state(gmod_ep), strict=True):
      self.assertEqual(p_e, p_r)
      np.testing.assert_allclose(
          np.asarray(g_e), np.asarray(g_r), rtol=2e-4, atol=2e-4, err_msg=f"Glm5Model EP=2 grad mismatch at {p_e}"
      )

    # (c) FSDP > 1, EP = 1 with capacity_factor=0.5 preserves zero full-expert weight all-gather & matches dense.
    mesh_fsdp_tp = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=devs[:4])
    shd_fsdp_tp = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh_fsdp_tp)
    with jax.sharding.set_mesh(mesh_fsdp_tp):
      exp_ft = modeling_glm5_3_flash.Glm5Experts(cfg_cap, rngs=nnx.Rngs(7), sharding=shd_fsdp_tp, moe=moe_cap)
      self._sync_nnx_vars(exp_cap_dense, exp_ft)
      x_ft = jax.device_put(
          x_skew, jax.sharding.NamedSharding(mesh_fsdp_tp, jax.sharding.PartitionSpec("fsdp", None, None))
      )
      i_ft = jax.device_put(
          idx_skew, jax.sharding.NamedSharding(mesh_fsdp_tp, jax.sharding.PartitionSpec("fsdp", None, None))
      )
      w_ft = jax.device_put(
          w_skew, jax.sharding.NamedSharding(mesh_fsdp_tp, jax.sharding.PartitionSpec("fsdp", None, None))
      )
      fn_ft = nnx.jit(lambda m, a, b, c: m(a, b, c))
      hlo_ft = fn_ft.lower(exp_ft, x_ft, i_ft, w_ft).compile().as_text()
      self.assertEmpty(
          re.findall(rf"f32\[{cfg_cap.n_routed_experts},[0-9,]+\].*all-gather(?:-start)?\(", hlo_ft),
          msg="Forbidden full-expert all-gather on FSDP=2, TP=2 with capacity_factor=0.5",
      )
      out_ft = fn_ft(exp_ft, x_ft, i_ft, w_ft)
    np.testing.assert_allclose(np.asarray(out_ft), np.asarray(out_cap_ref), rtol=1e-5, atol=1e-5)

  def test_fsdp_only_outside_shard_map_skips_sparsecore_ragged_sort(self):
    """Proves SparseCore ragged_sort is off outside shard_map (FSDP > 1, EP == 1) and active inside."""
    from maxtext.kernels.ragged import ragged_sort  # pylint: disable=import-outside-toplevel
    from maxtext.m3.core import kernels as m3_kernels  # pylint: disable=import-outside-toplevel
    from maxtext.m3.core import moe as m3_moe  # pylint: disable=import-outside-toplevel

    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    devs = jax.devices()
    cfg_rsort = _tiny_glm5_cfg(
        hidden_size=32,
        moe_intermediate_size=16,
        n_group=2,
        topk_group=1,
        compute_dtype="float32",
        param_dtype="float32",
    )
    moe_rsort = MoEConfig(kernel="gmm_v2", use_ragged_sort=True)
    moe_ref = modeling_glm5_3_flash.Glm5MoE(cfg_rsort, rngs=nnx.Rngs(17), moe=MoEConfig(kernel="dense"))
    x3d = jax.random.normal(jax.random.PRNGKey(19), (4, 2, 32), dtype=jnp.float32)
    cot3d = jax.random.normal(jax.random.PRNGKey(23), x3d.shape, dtype=jnp.float32)

    @nnx.jit
    def _step(m, inp, c):
      def _l(mod, z):
        y, _ = mod(z)
        return jnp.sum(y * c), y

      (_, y_v), (gmod_v, dx_v) = nnx.value_and_grad(_l, argnums=(0, 1), has_aux=True)(m, inp)
      return y_v, gmod_v, dx_v

    ref_y, _, ref_dx = _step(moe_ref, x3d, cot3d)
    mesh_fsdp = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=devs[:4])
    shd_fsdp = modeling_glm5_3_flash.Glm5Sharding.from_mesh(mesh_fsdp)
    with jax.sharding.set_mesh(mesh_fsdp):
      moe_fsdp = modeling_glm5_3_flash.Glm5MoE(cfg_rsort, rngs=nnx.Rngs(17), sharding=shd_fsdp, moe=moe_rsort)
      self._sync_nnx_vars(moe_ref, moe_fsdp)
      x_shd = jax.device_put(x3d, jax.sharding.NamedSharding(mesh_fsdp, jax.sharding.PartitionSpec("fsdp", None, None)))
      cot_shd = jax.device_put(cot3d, x_shd.sharding)
      with (
          mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
          mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=True),
          mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=AssertionError("must not run outside shard_map")),
          mock.patch.object(
              ragged_sort, "a2a_ragged_unsort", side_effect=AssertionError("must not run outside shard_map")
          ),
          mock.patch.object(m3_moe, "permute_ragged_rows", wraps=m3_moe.permute_ragged_rows) as perm_spy,
          mock.patch.object(m3_moe, "unpermute_ragged_rows", wraps=m3_moe.unpermute_ragged_rows) as unperm_spy,
      ):
        y_fsdp, _, dx_fsdp = _step(moe_fsdp, x_shd, cot_shd)
        self.assertEmpty(perm_spy.call_args_list)
        self.assertEmpty(unperm_spy.call_args_list)
    np.testing.assert_allclose(np.asarray(y_fsdp), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dx_fsdp), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)

    # Also verify 2D input on Glm5MoE works directly without _resolve_ep_size_and_mesh branching.
    y_2d, _ = moe_ref(x3d.reshape(-1, 32))
    np.testing.assert_allclose(np.asarray(y_2d), np.asarray(ref_y).reshape(-1, 32), rtol=1e-5, atol=1e-5)

    # Positive control: single-device executor still routes through permute_ragged_rows/unpermute_ragged_rows.
    exp_1d = modeling_glm5_3_flash.Glm5Experts(cfg_rsort, rngs=nnx.Rngs(17), moe=moe_rsort)
    with (
        mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=True),
        mock.patch.object(m3_moe, "permute_ragged_rows", wraps=m3_moe.permute_ragged_rows) as pos_perm_spy,
        mock.patch.object(m3_moe, "unpermute_ragged_rows", wraps=m3_moe.unpermute_ragged_rows) as pos_unperm_spy,
    ):
      idx_3d = jnp.zeros((4, 2, 2), dtype=jnp.int32)
      w_3d = jnp.full((4, 2, 2), 0.5, dtype=jnp.float32)
      _ = exp_1d(x3d, idx_3d, w_3d)
      self.assertNotEmpty(pos_perm_spy.call_args_list)
      self.assertNotEmpty(pos_unperm_spy.call_args_list)


@pytest.mark.cpu_only
class Glm5CausalLMContractTest(absltest.TestCase):
  """Verifies `Glm5Model` conforms to `m3.core.interfaces.CausalLM`."""

  def test_causal_lm_contract(self):
    mesh = m3_sharding.create_mesh(devices=jax.devices()[:1])
    cfg = _tiny_glm5_cfg(
        num_hidden_layers=2,
        layer_types=("linear_attention", "full_attention"),
        compute_dtype="float32",
        param_dtype="float32",
        num_nextn_predict_layers=1,
        router_aux_loss_coef=0.01,
        mtp_loss_scaling_factor=0.3,
    )
    moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
    with jax.set_mesh(mesh):
      model = modeling_glm5_3_flash.create_glm5_3_flash_model(cfg, mesh, moe=moe, rngs=nnx.Rngs(0))
    vocab_size = int(cfg.vocab_size)
    self.assertIsInstance(model, CausalLM)

    batch_size, seq_len = 1, 4
    inputs = jax.random.randint(jax.random.key(0), (batch_size, seq_len), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
    segment_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    weights = jnp.ones((batch_size, seq_len), dtype=jnp.float32)

    @nnx.jit
    def _run_with_weights(m: CausalLM, seg: jax.Array, w: jax.Array) -> CausalLMOutput:
      return m(inputs, positions, seg, targets=targets, weights=w, return_logits=True, deterministic=True)

    @nnx.jit
    def _run_hidden(m: CausalLM) -> tuple[CausalLMOutput, jax.Array, jax.Array]:
      out = m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=False, deterministic=True)
      assert out.hidden_states is not None
      head_3d = m.apply_output_head(out.hidden_states)
      flat_h = out.hidden_states.reshape(-1, out.hidden_states.shape[-1])
      head_2d = m.apply_output_head(flat_h).reshape(batch_size, seq_len, vocab_size)
      return out, head_3d, head_2d

    @nnx.jit
    def _run_eval_no_targets(m: CausalLM) -> CausalLMOutput:
      return m(inputs, positions, segment_ids, targets=None, return_logits=False, deterministic=True)

    @nnx.jit
    def _run_weights_none(m: CausalLM, seg: jax.Array) -> CausalLMOutput:
      return m(inputs, positions, seg, targets=targets, weights=None, return_logits=False, deterministic=True)

    prompt_masked_weights = jnp.array([[0, 0, 1, 1]], dtype=jnp.float32)
    padded_seg = jnp.array([[1, 1, 1, 0]], dtype=jnp.int32)
    padded_weights = (padded_seg != 0).astype(jnp.float32)

    with jax.set_mesh(mesh):
      out_full = _run_with_weights(model, segment_ids, weights)
      out_hidden, head_3d, head_2d = _run_hidden(model)
      out_eval = _run_eval_no_targets(model)
      out_masked = _run_with_weights(model, segment_ids, prompt_masked_weights)
      out_none = _run_weights_none(model, padded_seg)
      out_explicit = _run_with_weights(model, padded_seg, padded_weights)

    self.assertIsInstance(out_full, CausalLMOutput)
    self.assertIsInstance(out_hidden, CausalLMOutput)
    assert out_full.logits is not None
    self.assertIsNone(out_hidden.logits)
    self.assertIsNotNone(out_hidden.hidden_states)
    self.assertEqual(out_full.logits.shape, (batch_size, seq_len, vocab_size))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_full.logits))))
    np.testing.assert_allclose(np.asarray(head_3d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(head_2d), np.asarray(out_full.logits), rtol=1e-5, atol=1e-5)

    assert out_full.aux_loss is not None
    self.assertTrue(bool(jnp.isfinite(out_full.aux_loss)))
    self.assertIn("moe_lb_loss", out_full.aux_metrics)
    self.assertIn("mtp_loss", out_full.aux_metrics)
    self.assertIn("mtp_moe_lb_loss", out_full.aux_metrics)
    self.assertGreater(float(out_full.aux_loss), 0.0)
    self.assertGreater(float(out_full.aux_metrics["moe_lb_loss"]), 0.0)
    self.assertGreater(float(out_full.aux_metrics["mtp_loss"]), 0.0)
    expected_aux = float(cfg.router_aux_loss_coef) * float(out_full.aux_metrics["moe_lb_loss"]) + float(
        cfg.mtp_loss_scaling_factor
    ) * float(out_full.aux_metrics["mtp_loss"])
    np.testing.assert_allclose(float(out_full.aux_loss), expected_aux, rtol=1e-5, atol=1e-5)

    # `targets=None` skips MTP and keeps only weighted `moe_lb_loss`; prompt-masked `weights` affects `mtp_loss` only.
    self.assertNotIn("mtp_loss", out_eval.aux_metrics)
    self.assertNotIn("mtp_moe_lb_loss", out_eval.aux_metrics)
    assert out_eval.aux_loss is not None
    np.testing.assert_allclose(
        float(out_eval.aux_loss),
        float(cfg.router_aux_loss_coef) * float(out_eval.aux_metrics["moe_lb_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )
    self.assertNotAlmostEqual(
        float(out_masked.aux_metrics["mtp_loss"]),
        float(out_full.aux_metrics["mtp_loss"]),
        places=4,
    )
    np.testing.assert_allclose(
        np.asarray(out_masked.aux_metrics["moe_lb_loss"]),
        np.asarray(out_full.aux_metrics["moe_lb_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )

    # `weights=None` falls back to `(segment_ids != 0)` for MTP (used by `m3/train/loop.py`),
    # and unsupported `extras` / legacy `return_aux` fail fast.
    assert out_none.aux_loss is not None and out_explicit.aux_loss is not None
    np.testing.assert_allclose(
        np.asarray(out_none.aux_metrics["mtp_loss"]),
        np.asarray(out_explicit.aux_metrics["mtp_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(float(out_none.aux_loss), float(out_explicit.aux_loss), rtol=1e-6, atol=1e-6)
    with self.assertRaisesRegex(ValueError, "Extras are not supported"):
      model(inputs, positions, segment_ids, extras={"images": jnp.zeros((1,), dtype=jnp.float32)})
    with self.assertRaisesRegex(TypeError, "return_aux"):
      model(inputs, positions, segment_ids, return_aux=True)

    params = nnx.state(model, nnx.Param)
    mask = model.trainable_mask(params)
    self.assertEqual(jax.tree.structure(mask), jax.tree.structure(params))
    indexer_flags, trainable_flags = [], []
    for path, is_trainable in jax.tree_util.tree_leaves_with_path(mask):
      self.assertIsInstance(is_trainable, bool)
      key = jax.tree_util.keystr(path)
      if "indexer" in key or "e_score_correction_bias" in key:
        indexer_flags.append(is_trainable)
      else:
        trainable_flags.append(is_trainable)
    self.assertNotEmpty(indexer_flags)
    self.assertNotEmpty(trainable_flags)
    self.assertFalse(any(indexer_flags))
    self.assertTrue(all(trainable_flags))

    all_vars = nnx.state(model, (nnx.Param, modeling_glm5_3_flash.Glm5RouterBias))
    bias_flags = [
        flag
        for path, flag in jax.tree_util.tree_leaves_with_path(model.trainable_mask(all_vars))
        if "e_score_correction_bias" in jax.tree_util.keystr(path)
    ]
    self.assertNotEmpty(bias_flags)
    self.assertFalse(any(bias_flags))

    # Backward `value_and_grad` parity between `return_logits=True` and `return_logits=False` + `apply_output_head`.
    gd, p_init, rest = nnx.split(model, nnx.Param, ...)

    def _loss_full(p):
      m = nnx.merge(gd, p, rest)
      out = m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=True, deterministic=True)
      assert out.logits is not None and out.aux_loss is not None
      ce, _, _ = modeling_glm5_3_flash.compute_glm5_cross_entropy_loss(out.logits, targets, weights)
      return ce + out.aux_loss

    def _loss_deferred(p):
      m = nnx.merge(gd, p, rest)
      out = m(inputs, positions, segment_ids, targets=targets, weights=weights, return_logits=False, deterministic=True)
      assert out.hidden_states is not None and out.aux_loss is not None
      logits = m.apply_output_head(out.hidden_states)
      ce, _, _ = modeling_glm5_3_flash.compute_glm5_cross_entropy_loss(logits, targets, weights)
      return ce + out.aux_loss

    with jax.set_mesh(mesh):
      val_full, grad_full = jax.jit(jax.value_and_grad(_loss_full))(p_init)
      val_def, grad_def = jax.jit(jax.value_and_grad(_loss_deferred))(p_init)
    np.testing.assert_allclose(float(val_def), float(val_full), rtol=1e-4, atol=1e-4)
    lm_head_grad = nnx.to_pure_dict(grad_def)["lm_head"]["kernel"]
    self.assertGreater(float(jnp.max(jnp.abs(lm_head_grad))), 0.0)
    for g_full, g_def in zip(
        jax.tree.leaves(nnx.to_pure_dict(grad_full)),
        jax.tree.leaves(nnx.to_pure_dict(grad_def)),
        strict=True,
    ):
      np.testing.assert_allclose(np.asarray(g_def), np.asarray(g_full), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  absltest.main()
