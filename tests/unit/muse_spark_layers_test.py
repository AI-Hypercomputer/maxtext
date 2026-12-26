# Copyright 2023–2026 Google LLC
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

"""Fast Torch-free CPU unit tests for MaxText Muse-Spark layers and scanned decoder."""

from __future__ import annotations

import os
import re
import types
import unittest

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.common.common_types import (
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
)
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.models import muse_spark
from maxtext.utils import maxtext_utils, model_creation_utils, muon_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR

BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

EMB, Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 16
# Expert parallelism dispatches token rows as `[dim / 128, 128]` tiles, so the expert dims are multiples of 128.
MLP, MOE_IN, MOE_MLP, EXPERTS, TOPK = 64, 128, 128, 4, 2
SLIDING_WINDOW = 4
VOCAB = 64

# Training flags for 256 TPU v7x chips (512 TensorCores) with EP=8 over the z ring and FSDP=64 over (x, y, core).
TPU7X_256_TRAINING_FLAGS = {
    "dtype": "bfloat16",
    "weight_dtype": "bfloat16",
    # Mesh: expert parallelism over the z ring, FSDP over the (x, y) plane and the two cores of a chip.
    "custom_mesh": "ep8_z_fsdp64_xycore",
    "ici_fsdp_parallelism": 64,
    "ici_expert_parallelism": 8,
    "logical_axis_rules": [["embed", ["fsdp"]], ["embed_attn", ["fsdp"]], ["embed_vocab", ["fsdp"]]],
    "sharding_tolerance": 0.05,
    # Tokamax Splash attention with sequence-minor layouts.
    "attention": "flash",
    "use_tokamax_splash": True,
    "sa_q_layout": "SEQ_MINOR",
    "sa_k_layout": "SEQ_MINOR",
    "sa_v_layout": "SEQ_MINOR",
    "local_sa_q_layout": "SEQ_MINOR",
    "local_sa_k_layout": "SEQ_MINOR",
    "local_sa_v_layout": "SEQ_MINOR",
    "sa_use_fused_bwd_kernel": True,
    "local_sa_use_fused_bwd_kernel": True,
    # Expert matmuls and dispatch.
    "use_tokamax_gmm": True,
    "use_gmm_v2": True,
    "ragged_buffer_factor": 2.0,
    "muse_spark_moe_num_token_chunks": 2,
    # Memory: what the backward pass keeps instead of recomputing.
    "remat_policy": "custom",
    "decoder_layer_input": "remat",
    "attention_out": "remat",
    "context": "device",
    "moe_combined": "device",
    "moe_routing_maps": "device",
    "out_proj": "device",
    "value_proj": "device",
    "query_proj": "remat",
    "key_proj": "remat",
    "mlpwi": "remat",
    "pre_expert_norm": "device",
    "mlpwo": "remat",
    "num_vocab_tiling": 1,
    "tie_lm_head_cotangents": True,
}


def _collect_while_body_collectives(hlo_txt: str) -> tuple[set[str], list[str]]:
  """Returns `(visited_while_bodies, collective_instructions)` transitively reachable from HLO `while` `body=`."""
  comps: dict[str, list[str]] = {}
  cur_name: str | None = None
  cur_instrs: list[str] = []
  for raw_line in hlo_txt.splitlines():
    stripped = raw_line.strip()
    if not stripped:
      continue
    if not raw_line.startswith(" ") and stripped.endswith("{"):
      m = re.match(r"^(?:ENTRY\s+)?%?([^\s(]+)\s*\(", stripped)
      cur_name = m.group(1) if m else None
      cur_instrs = []
    elif cur_name is not None and not raw_line.startswith(" ") and stripped == "}":
      comps[cur_name] = cur_instrs
      cur_name = None
    elif cur_name is not None:
      if stripped.startswith(("%", "ROOT ")) or not cur_instrs:
        cur_instrs.append(stripped)
      else:
        cur_instrs[-1] += " " + stripped

  queue: list[str] = []
  for instrs in comps.values():
    for instr in instrs:
      if re.search(r"\bwhile\(", instr):
        queue.extend(re.findall(r"\bbody=%?([A-Za-z0-9_.-]+)", instr))

  visited: set[str] = set()
  violations: list[str] = []
  while queue:
    cname = queue.pop()
    if cname in visited or cname not in comps:
      continue
    visited.add(cname)
    for instr in comps[cname]:
      queue.extend(
          re.findall(
              r"\b(?:body|condition|calls|to_apply|true_computation|false_computation)=%?([A-Za-z0-9_.-]+)",
              instr,
          )
      )
      if re.search(r"\b(?:all-gather|reduce-scatter)(?:-start|-done)?\(", instr):
        violations.append(f"{cname}: {instr}")
  return visited, violations


def _assert_no_while_body_collectives(test_case: unittest.TestCase, hlo_txt: str) -> None:
  """Asserts compiled HLO visits >= 1 `while` body computation and contains zero `all-gather`/`reduce-scatter` inside."""
  visited, violations = _collect_while_body_collectives(hlo_txt)
  test_case.assertGreaterEqual(len(visited), 1, "Expected >= 1 while body computation in compiled HLO")
  test_case.assertEqual(violations, [], f"Unexpected FSDP collectives inside while body: {violations[:3]}")


def make_config(**kwargs):
  """Builds a minimal Muse-Spark MaxText config for fast CPU unit tests."""
  overrides = {
      "model_name": "muse-spark-816b-a42b",
      "override_model_config": True,
      "base_emb_dim": EMB,
      "base_num_query_heads": Q_HEADS,
      "base_num_kv_heads": KV_HEADS,
      "head_dim": HEAD_DIM,
      "base_mlp_dim": MLP,
      "moe_expert_input_dim": MOE_IN,
      "base_moe_mlp_dim": MOE_MLP,
      "num_experts": EXPERTS,
      "num_experts_per_tok": TOPK,
      "shared_experts": 0,
      "routed_scaling_factor": 1.0,
      "routed_score_func": "sigmoid",
      "routed_bias": True,
      "norm_topk_prob": True,
      "first_num_dense_layers": 0,
      "inhomogeneous_layer_cycle_interval": 4,
      "sliding_window_size": SLIDING_WINDOW,
      "vocab_size": VOCAB,
      "base_num_decoder_layers": 6,
      "per_device_batch_size": 1,
      "max_target_length": 8,
      "max_prefill_predict_length": 4,
      "max_position_embeddings": 64,
      "original_max_position_embeddings": 64,
      "scan_layers": False,
      "attention": "dot_product",
      "sparse_matmul": False,
      "capacity_factor": -1,
      "matmul_precision": "highest",
      "dtype": "float32",
      "weight_dtype": "float32",
      "float32_logits": True,
      "float32_qk_product": True,
      "dropout_rate": 0.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
  }
  overrides.update(kwargs)
  return pyconfig.initialize(["", BASE_CONFIG], **overrides)


def copy_unscanned_to_scanned(unscanned_model, scanned_model, cfg_s):
  """Copies parameters and MoE router biases from an unscanned Muse-Spark model into a scanned one."""
  scanned_model.token_embedder.embedding[...] = unscanned_model.token_embedder.embedding[...]
  scanned_model.decoder.decoder_norm.scale[...] = unscanned_model.decoder.decoder_norm.scale[...]
  scanned_model.decoder.logits_dense.kernel[...] = unscanned_model.decoder.logits_dense.kernel[...]

  num_prefix, num_blocks = muse_spark.scan_layout(cfg_s)
  cycle = cfg_s.inhomogeneous_layer_cycle_interval

  for i in range(num_prefix):
    nnx.update(getattr(scanned_model.decoder, f"layers_{i}"), nnx.state(getattr(unscanned_model.decoder, f"layers_{i}")))

  if num_blocks > 0:
    scan_axis = cfg_s.param_scan_axis
    for sub_id in range(cycle):
      dst_sub = getattr(scanned_model.decoder.scanned_blocks, f"layers_{sub_id}")
      src_states = [
          nnx.to_flat_state(nnx.state(getattr(unscanned_model.decoder, f"layers_{num_prefix + b * cycle + sub_id}")))
          for b in range(num_blocks)
      ]
      dst_flat = nnx.to_flat_state(nnx.state(dst_sub))
      updated_flat = []
      for idx, (path, dst_var) in enumerate(dst_flat):
        if isinstance(dst_var, (nnx.RngState, nnx.Intermediate)):
          updated_flat.append((path, dst_var))
          continue
        axis = scan_axis if isinstance(dst_var, nnx.Param) else 0
        stacked = jnp.stack([src_states[b][idx][1].get_value() for b in range(num_blocks)], axis=axis)
        updated_flat.append((path, dst_var.replace(stacked)))
      nnx.update(dst_sub, nnx.from_flat_state(updated_flat))


@pytest.mark.cpu_only
class MuseSparkStandaloneLayersTest(unittest.TestCase):
  """Fast Torch-free unit tests for Muse-Spark modules, sharding, and scan layout."""

  @classmethod
  def setUpClass(cls):
    cls.config = make_config()
    cls.mesh = Mesh(maxtext_utils.create_device_mesh(cls.config), cls.config.mesh_axes)
    cls.single_mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1,) * len(cls.config.mesh_axes)), cls.config.mesh_axes)

  def test_layer_pattern_and_scan_layout(self):
    def stub(num_layers, first_dense=0, cycle=4, experts=EXPERTS):
      return types.SimpleNamespace(
          first_num_dense_layers=first_dense,
          inhomogeneous_layer_cycle_interval=cycle,
          num_decoder_layers=num_layers,
          num_experts=experts,
      )

    cfg62 = stub(62)
    self.assertEqual(muse_spark.scan_layout(cfg62), (2, 15))
    full_indices = [i for i in range(62) if muse_spark.is_full_attention_layer(i, cfg62)]
    self.assertEqual(full_indices, list(range(1, 62, 4)))
    self.assertTrue(all(muse_spark.is_moe_layer(i, cfg62) for i in range(62)))

    # Dense prefix forces extra whole cycle(s) into unrolled prefix so scanned cycles stay homogeneous MoE.
    cfg_dense_prefix = stub(62, first_dense=3)
    self.assertEqual(muse_spark.scan_layout(cfg_dense_prefix), (6, 14))
    self.assertEqual([muse_spark.is_moe_layer(i, cfg_dense_prefix) for i in range(5)], [False, False, False, True, True])
    self.assertEqual(muse_spark.scan_layout(stub(6, experts=1)), (6, 0))

  def test_norms_and_residual_gate(self):
    x = jnp.asarray(np.random.RandomState(0).randn(2, 5, EMB), dtype=jnp.float32)
    y = jnp.asarray(np.random.RandomState(1).randn(2, 5, EMB), dtype=jnp.float32)

    rms_noscale = muse_spark.MuseSparkRMSNorm(EMB, epsilon=1e-8, dtype=jnp.float32, with_scale=False, rngs=nnx.Rngs(0))
    self.assertFalse(hasattr(rms_noscale, "scale") and rms_noscale.scale is not None)
    ref_noscale = x * jnp.power(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-8, -0.5)
    np.testing.assert_allclose(rms_noscale(x), ref_noscale, atol=1e-6, rtol=1e-6)
    self.assertEqual(rms_noscale(x.astype(jnp.bfloat16)).dtype, jnp.bfloat16)

    # Centered RMSNorm in bf16: `(bf16(1.0) + scale_bf16).astype(fp32)`.
    crms_bf16 = muse_spark.MuseSparkCenteredRMSNorm(
        EMB,
        epsilon=1e-5,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        rngs=nnx.Rngs(2),
    )
    scale_bf16 = jnp.asarray(np.random.RandomState(3).randn(EMB) * 0.1, dtype=jnp.bfloat16)
    crms_bf16.scale[...] = scale_bf16
    x_bf16 = x.astype(jnp.bfloat16)
    with jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
      out_crms = crms_bf16(x_bf16)
    x_fp32 = x_bf16.astype(jnp.float32)
    expected_crms = (
        x_fp32
        * jax.lax.rsqrt(jnp.mean(jnp.square(x_fp32), axis=-1, keepdims=True) + 1e-5)
        * (jnp.asarray(1.0, dtype=jnp.bfloat16) + scale_bf16).astype(jnp.float32)
    ).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out_crms), np.asarray(expected_crms))

    # Input-scaled RMSNorm rounds `x * (1 + scale)` to input dtype before fp32 variance.
    irms_bf16 = muse_spark.MuseSparkInputScaledRMSNorm(
        EMB, epsilon=1e-8, dtype=jnp.bfloat16, weight_dtype=jnp.bfloat16, rngs=nnx.Rngs(4)
    )
    irms_bf16.scale[...] = scale_bf16
    out_irms = irms_bf16(x_bf16)
    scaled_bf16 = (x_fp32 * (jnp.asarray(1.0, dtype=jnp.bfloat16) + scale_bf16).astype(jnp.float32)).astype(jnp.bfloat16)
    scaled_fp32 = scaled_bf16.astype(jnp.float32)
    expected_irms = (
        scaled_fp32 * jax.lax.rsqrt(jnp.mean(jnp.square(scaled_fp32), axis=-1, keepdims=True) + 1e-8)
    ).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out_irms), np.asarray(expected_irms))

    # Residual gate always keeps `gate` in fp32 and initializes with normal(stddev=0.02).
    res_gate = muse_spark.MuseSparkResidualGate(EMB, temperature=0.3, weight_dtype=jnp.bfloat16, rngs=nnx.Rngs(5))
    gate_val = res_gate.gate.get_value()
    self.assertEqual(gate_val.dtype, jnp.float32)
    self.assertGreater(float(jnp.linalg.norm(gate_val)), 0.0)
    w = gate_val / 0.3
    beta = jax.nn.sigmoid(w)
    alpha = jnp.sqrt(jnp.maximum(jax.nn.sigmoid(-w) * (1.0 + beta), 1e-3))
    expected_gate = alpha * x + beta * y
    np.testing.assert_allclose(res_gate(x, y), expected_gate, atol=1e-6, rtol=1e-6)

  def test_bf16_norm_and_residual_gate_custom_vjp_grads(self):
    """Verifies all bf16 custom-VJP norm and residual-gate backward passes match plain reference math."""
    rng = np.random.RandomState(42)
    x = jnp.asarray(rng.randn(2, 5, EMB), dtype=jnp.bfloat16)
    y = jnp.asarray(rng.randn(2, 5, EMB), dtype=jnp.bfloat16)
    scale = jnp.asarray(rng.randn(EMB) * 0.1, dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.randn(EMB) * 0.2, dtype=jnp.float32)
    cotangent = jnp.asarray(rng.randn(2, 5, EMB), dtype=jnp.float32)
    eps = 1e-5

    def weighted_loss(out, w=cotangent):
      return jnp.sum(out.astype(jnp.float32) * w)

    # 1. MuseSparkRMSNorm(with_scale=False) -> `_rms_norm_pow_no_scale_save_rstd`
    rms_noscale = muse_spark.MuseSparkRMSNorm(EMB, epsilon=eps, dtype=jnp.bfloat16, with_scale=False, rngs=nnx.Rngs(0))

    def ref_rms_noscale(x_in):
      xf = x_in.astype(jnp.float32)
      return (xf * jnp.power(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps, -0.5)).astype(x_in.dtype)

    (g_x_actual,) = jax.grad(lambda x_in: weighted_loss(rms_noscale(x_in)), argnums=(0,))(x)
    (g_x_ref,) = jax.grad(lambda x_in: weighted_loss(ref_rms_noscale(x_in)), argnums=(0,))(x)
    np.testing.assert_allclose(g_x_actual.astype(jnp.float32), g_x_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)

    # 2. MuseSparkRMSNorm(with_scale=True) -> `_rms_norm_pow_with_scale_save_rstd`
    def actual_rms_scale(x_in, s_in):
      return muse_spark._rms_norm_pow_with_scale_save_rstd(x_in, s_in, eps)  # pylint: disable=protected-access

    def ref_rms_scale(x_in, s_in):
      xf = x_in.astype(jnp.float32)
      rstd = jnp.power(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps, -0.5)
      return ((xf * rstd) * s_in.astype(jnp.float32)).astype(x_in.dtype)

    g_x_actual, g_s_actual = jax.grad(lambda x_in, s_in: weighted_loss(actual_rms_scale(x_in, s_in)), argnums=(0, 1))(
        x, scale
    )
    g_x_ref, g_s_ref = jax.grad(lambda x_in, s_in: weighted_loss(ref_rms_scale(x_in, s_in)), argnums=(0, 1))(x, scale)
    np.testing.assert_allclose(g_x_actual.astype(jnp.float32), g_x_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_s_actual.astype(jnp.float32), g_s_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)

    # 3. MuseSparkCenteredRMSNorm -> `_centered_rms_norm_save_rstd`
    def actual_crms(x_in, s_in):
      return muse_spark._centered_rms_norm_save_rstd(x_in, s_in, eps)  # pylint: disable=protected-access

    def ref_crms(x_in, s_in):
      xf = x_in.astype(jnp.float32)
      rstd = jax.lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps)
      s_f32 = (jnp.asarray(1.0, dtype=s_in.dtype) + s_in).astype(jnp.float32)
      return ((xf * rstd) * s_f32).astype(x_in.dtype)

    g_x_actual, g_s_actual = jax.grad(lambda x_in, s_in: weighted_loss(actual_crms(x_in, s_in)), argnums=(0, 1))(x, scale)
    g_x_ref, g_s_ref = jax.grad(lambda x_in, s_in: weighted_loss(ref_crms(x_in, s_in)), argnums=(0, 1))(x, scale)
    np.testing.assert_allclose(g_x_actual.astype(jnp.float32), g_x_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_s_actual.astype(jnp.float32), g_s_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)

    # 4. MuseSparkInputScaledRMSNorm -> `_input_scaled_rms_norm_save_rstd` (both 2D and 3D tiled layouts)
    x_2d = jnp.reshape(x, (-1, EMB))
    cotangent_2d = jnp.reshape(cotangent, (-1, EMB))
    x_3d = jnp.reshape(x, (-1, 4, EMB // 4))
    cotangent_3d = jnp.reshape(cotangent, (-1, 4, EMB // 4))

    def ref_irms(x_in, s_in):
      s_f32 = (jnp.asarray(1.0, dtype=s_in.dtype) + s_in).astype(jnp.float32)
      if x_in.ndim == 3:
        s_f32 = jnp.reshape(s_f32, (1, x_in.shape[1], x_in.shape[2]))
        norm_axis = (-2, -1)
      else:
        norm_axis = -1
      scaled = (x_in.astype(jnp.float32) * s_f32).astype(x_in.dtype).astype(jnp.float32)
      rstd = jax.lax.rsqrt(jnp.mean(jnp.square(scaled), axis=norm_axis, keepdims=True) + eps)
      return (scaled * rstd).astype(x_in.dtype)

    for x_case, w_case in ((x_2d, cotangent_2d), (x_3d, cotangent_3d)):
      g_x_actual, g_s_actual = jax.grad(
          lambda x_in, s_in, w=w_case: weighted_loss(
              muse_spark._input_scaled_rms_norm_save_rstd(x_in, s_in, eps), w  # pylint: disable=protected-access
          ),
          argnums=(0, 1),
      )(x_case, scale)
      g_x_ref, g_s_ref = jax.grad(
          lambda x_in, s_in, w=w_case: weighted_loss(ref_irms(x_in, s_in), w),
          argnums=(0, 1),
      )(x_case, scale)
      np.testing.assert_allclose(g_x_actual.astype(jnp.float32), g_x_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(g_s_actual.astype(jnp.float32), g_s_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)

    # 5. MuseSparkResidualGate -> `_residual_gate_save_compact`
    def ref_residual_gate(r_in, h_in, g_in):
      w = g_in.astype(jnp.float32) / 0.3
      beta = jax.nn.sigmoid(w)
      alpha = jnp.sqrt(jnp.maximum(jax.nn.sigmoid(-w) * (1.0 + beta), 1e-3))
      return (alpha * r_in.astype(jnp.float32) + beta * h_in.astype(jnp.float32)).astype(r_in.dtype)

    g_r_actual, g_h_actual, g_g_actual = jax.grad(
        lambda r_in, h_in, g_in: weighted_loss(
            muse_spark._residual_gate_save_compact(r_in, h_in, g_in, 0.3, 1e-3)  # pylint: disable=protected-access
        ),
        argnums=(0, 1, 2),
    )(x, y, gate)
    g_r_ref, g_h_ref, g_g_ref = jax.grad(
        lambda r_in, h_in, g_in: weighted_loss(ref_residual_gate(r_in, h_in, g_in)),
        argnums=(0, 1, 2),
    )(x, y, gate)
    np.testing.assert_allclose(g_r_actual.astype(jnp.float32), g_r_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_h_actual.astype(jnp.float32), g_h_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(g_g_actual, g_g_ref, atol=1e-5, rtol=1e-5)

  def test_attention_flags_sliding_window_and_kv_cache(self):
    cfg_no_fp32 = make_config(float32_logits=False, float32_qk_product=False, attention_bias=True)
    attn_no_fp32 = muse_spark.MuseSparkAttention(
        config=cfg_no_fp32,
        num_query_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        max_target_length=8,
        mesh=self.single_mesh,
        attention_kernel="dot_product",
        inputs_q_shape=(1, 6, EMB),
        inputs_kv_shape=(1, 6, EMB),
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        is_full_attention=False,
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    self.assertFalse(attn_no_fp32.attention_op.float32_logits)
    self.assertFalse(attn_no_fp32.attention_op.float32_qk_product)
    self.assertTrue(attn_no_fp32.query.use_bias)
    self.assertFalse(attn_no_fp32.gate_proj.use_bias)

    seq = 6  # > SLIDING_WINDOW (4): token 5 cannot attend to token 0 on sliding layers, but can on full layers.
    dev0 = self.single_mesh.devices.flat[0]
    x = jax.device_put(jnp.asarray(np.random.RandomState(7).randn(1, seq, EMB), dtype=jnp.float32), dev0)
    x_perturbed = x.at[:, 0, :].add(5.0)
    pos = jax.device_put(jnp.arange(seq, dtype=jnp.int32)[None, :], dev0)
    seg = jax.device_put(jnp.ones((1, seq), dtype=jnp.int32), dev0)

    @nnx.jit
    def run_train(attn, xin):
      out, _ = attn(xin, xin, pos, decoder_segment_ids=seg, model_mode=MODEL_MODE_TRAIN, deterministic=True)
      return out

    @nnx.jit
    def run_prefill(attn, xin, p, s):
      out, _ = attn(xin, xin, p, decoder_segment_ids=s, model_mode=MODEL_MODE_PREFILL, deterministic=True)
      return out

    @nnx.jit
    def run_ar_step(attn, xin, p, s):
      out, _ = attn(xin, xin, p, decoder_segment_ids=s, model_mode=MODEL_MODE_AUTOREGRESSIVE, deterministic=True)
      return out

    with jax.set_mesh(self.single_mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
      attn_sliding = muse_spark.MuseSparkAttention(
          config=self.config,
          num_query_heads=Q_HEADS,
          num_kv_heads=KV_HEADS,
          head_dim=HEAD_DIM,
          max_target_length=8,
          mesh=self.single_mesh,
          attention_kernel="dot_product",
          inputs_q_shape=(1, 4, EMB),
          inputs_kv_shape=(1, 4, EMB),
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          max_prefill_predict_length=4,
          is_full_attention=False,
          model_mode=MODEL_MODE_PREFILL,
          rngs=nnx.Rngs(params=10, dropout=11),
      )
      attn_full = muse_spark.MuseSparkAttention(
          config=self.config,
          num_query_heads=Q_HEADS,
          num_kv_heads=KV_HEADS,
          head_dim=HEAD_DIM,
          max_target_length=8,
          mesh=self.single_mesh,
          attention_kernel="dot_product",
          inputs_q_shape=(1, 4, EMB),
          inputs_kv_shape=(1, 4, EMB),
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          max_prefill_predict_length=4,
          is_full_attention=True,
          model_mode=MODEL_MODE_PREFILL,
          rngs=nnx.Rngs(params=12, dropout=13),
      )

      out_s1 = run_train(attn_sliding, x)
      out_s2 = run_train(attn_sliding, x_perturbed)
      np.testing.assert_allclose(out_s1[:, -1], out_s2[:, -1], atol=1e-6, rtol=1e-6)

      out_f1 = run_train(attn_full, x)
      out_f2 = run_train(attn_full, x_perturbed)
      self.assertGreater(float(jnp.max(jnp.abs(out_f1[:, -1] - out_f2[:, -1]))), 1e-3)

      # Prefill + AR decode parity against train-mode forward pass.
      prompt, pad = 3, 4
      xp = jnp.concatenate([x[:, :prompt], jnp.zeros((1, pad - prompt, EMB), dtype=jnp.float32)], axis=1)
      pos_p = jnp.arange(pad, dtype=jnp.int32)[None, :]
      seg_p = (jnp.arange(pad) < prompt).astype(jnp.int32)[None, :]
      ar_seg = jnp.ones((1, 1), dtype=jnp.int32)
      for attn, ref in ((attn_sliding, out_s1), (attn_full, out_f1)):
        out_p = run_prefill(attn, xp, pos_p, seg_p)
        np.testing.assert_allclose(out_p[:, :prompt], ref[:, :prompt], atol=1e-5, rtol=1e-5)
        for t in range(prompt, seq):
          out_t = run_ar_step(attn, x[:, t : t + 1], jnp.array([[t]], dtype=jnp.int32), ar_seg)
          np.testing.assert_allclose(out_t[:, 0], ref[:, t], atol=1e-5, rtol=1e-5)

  def test_moe_losses_expert_parallel_guard_and_sharded_grads(self):
    aux_batch = 2
    dev0 = self.single_mesh.devices.flat[0]
    x_aux = jax.device_put(jnp.asarray(np.random.RandomState(22).randn(aux_batch, 4, EMB), dtype=jnp.float32), dev0)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (aux_batch, 4)), dev0)
    seg = jax.device_put(jnp.ones((aux_batch, 4), dtype=jnp.int32), dev0)

    @nnx.jit
    def run_layer_aux(layer, x_in):
      layer(x_in, seg, pos, deterministic=True, model_mode=MODEL_MODE_TRAIN)
      return nnx.pop(layer, nnx.Intermediate)["moe_lb_loss"].get_value()

    @nnx.jit
    def run_moe_aux(moe, x_in):
      _, lb_loss = moe(x_in)
      return lb_loss

    cfg_aux = make_config(
        moe_expert_input_dim=16,
        base_moe_mlp_dim=16,
        load_balance_loss_weight=0.02,
        moe_use_megatron_seq_aux_loss=False,
    )
    with jax.set_mesh(self.single_mesh), nn_partitioning.axis_rules(cfg_aux.logical_axis_rules):
      layer_aux = muse_spark.MuseSparkDecoderLayer(
          config=cfg_aux,
          mesh=self.single_mesh,
          model_mode=MODEL_MODE_TRAIN,
          layer_idx=0,
          rngs=nnx.Rngs(params=20, dropout=21),
      )
      lb_loss = run_layer_aux(layer_aux, x_aux)
    self.assertGreater(float(lb_loss[0]), 0.0)

    cfg_megatron_aux = make_config(
        moe_expert_input_dim=16,
        base_moe_mlp_dim=16,
        load_balance_loss_weight=0.02,
        moe_use_megatron_seq_aux_loss=True,
    )
    with jax.set_mesh(self.single_mesh), nn_partitioning.axis_rules(cfg_megatron_aux.logical_axis_rules):
      moe_aux = muse_spark.MuseSparkMoE(cfg_megatron_aux, self.single_mesh, rngs=nnx.Rngs(params=20))
      megatron_lb_loss = run_moe_aux(moe_aux, x_aux)
    self.assertGreater(float(megatron_lb_loss), 0.0)

    # Indivisible `num_experts % ep_size != 0` must raise a clear ValueError.
    if jax.device_count() >= 2:
      ep_mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(2), ("expert",))
      moe_bad_ep = muse_spark.MuseSparkMoE(make_config(num_experts=3), ep_mesh, rngs=nnx.Rngs(params=23))
      with self.assertRaisesRegex(ValueError, "divisible by expert mesh size"):
        moe_bad_ep(jnp.zeros((2, 4, EMB), jnp.float32))

    # Expert parallelism needs an expert input dim that is a multiple of 128.
    if jax.device_count() >= 2:
      cfg_bad_dim = make_config(
          moe_expert_input_dim=16, ici_fsdp_parallelism=1, ici_expert_parallelism=jax.device_count()
      )
      mesh_bad_dim = Mesh(maxtext_utils.create_device_mesh(cfg_bad_dim), cfg_bad_dim.mesh_axes)
      with jax.set_mesh(mesh_bad_dim), nn_partitioning.axis_rules(cfg_bad_dim.logical_axis_rules):
        moe_bad_dim = muse_spark.MuseSparkMoE(cfg_bad_dim, mesh_bad_dim, rngs=nnx.Rngs(params=26))
        with self.assertRaisesRegex(ValueError, "multiple of 128"):
          moe_bad_dim(jnp.zeros((jax.device_count(), 4, EMB), jnp.float32))

    # `moe_tc_ragged_weights_on_activation=True` must raise ValueError because `post_expert_norm`
    # normalizes each expert output before weighting by `top_k_weights`.
    cfg_bad_moe = make_config(moe_tc_ragged_weights_on_activation=True)
    with self.assertRaisesRegex(ValueError, "moe_tc_ragged_weights_on_activation=False"):
      muse_spark.MuseSparkMoE(cfg_bad_moe, self.mesh, rngs=nnx.Rngs(params=25))

    # Compare single-device reference against multi-device FSDP+TP (indivisible batch=3) and FSDP+EP (divisible
    # batch=4 with real EP `all_gather` and `-1` `ep_valid_c` `all_gather`) on every PR; extended sweeps run in
    # `test_moe_sharded_grads_extended_meshes`.
    div_batch = max(2, jax.device_count())
    mesh_cases = []
    if jax.device_count() >= 2 and jax.device_count() % 2 == 0:
      mesh_cases.append(({"ici_fsdp_parallelism": jax.device_count() // 2, "ici_tensor_parallelism": 2}, 3, False))
      mesh_cases.append(
          (
              {
                  "ici_fsdp_parallelism": jax.device_count() // 2,
                  "ici_expert_parallelism": 2,
                  "ragged_buffer_factor": 2.0,
              },
              div_batch,
              True,
          )
      )
    if not mesh_cases:
      mesh_cases.append(({}, 3, True))
    self._assert_moe_sharded_parity_cases(mesh_cases)

  def _assert_moe_sharded_parity_cases(self, mesh_cases):
    """Checks forward/backward (and optional `-1` forced routing) parity of sharded `MuseSparkMoE` vs single-device."""
    single_mesh = self.single_mesh
    ref_moe = muse_spark.MuseSparkMoE(self.config, single_mesh, rngs=nnx.Rngs(params=24))
    ref_flat = dict(nnx.to_flat_state(nnx.state(ref_moe)))

    @nnx.jit
    def eval_moe_and_grads(m, xin, pr):
      def loss_fn(mod, x_arg):
        out, _ = mod(x_arg)
        return jnp.sum(out * pr), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    @nnx.jit
    def eval_moe_forced_fwd(m, xin, forced):
      out, _ = m(xin, forced_routed_experts=forced)
      return out

    needed_batches = sorted({b for _, b, _ in mesh_cases})
    forced_batches = {b for _, b, check_f in mesh_cases if check_f}
    batch_inputs = {}
    ref_outputs = {}
    for batch in needed_batches:
      xb_np = np.random.RandomState(30 + batch).randn(batch, 5, EMB).astype(np.float32)
      probe_np = np.random.RandomState(40 + batch).randn(batch, 5, EMB).astype(np.float32)
      forced_np = np.zeros((batch, 5, TOPK), dtype=np.int32)
      forced_np[:, :, 0] = 1
      forced_np[:, :, 1] = 3
      forced_np[:, -1:, :] = -1
      batch_inputs[batch] = (xb_np, probe_np, forced_np)

      xb_ref = jax.device_put(jnp.asarray(xb_np), single_mesh.devices.flat[0])
      pr_ref = jax.device_put(jnp.asarray(probe_np), single_mesh.devices.flat[0])
      with jax.set_mesh(single_mesh), nn_partitioning.axis_rules(self.config.logical_axis_rules):
        (_, ref_y), (ref_grads, ref_dx) = eval_moe_and_grads(ref_moe, xb_ref, pr_ref)
        ref_y_forced = None
        if batch in forced_batches:
          forced_ref = jax.device_put(jnp.asarray(forced_np), single_mesh.devices.flat[0])
          ref_y_forced = eval_moe_forced_fwd(ref_moe, xb_ref, forced_ref)
      ref_outputs[batch] = (ref_y, ref_grads, ref_dx, ref_y_forced)

    for mesh_kw, batch, check_forced in mesh_cases:
      cfg_m = make_config(**mesh_kw)
      mesh_m = Mesh(maxtext_utils.create_device_mesh(cfg_m), cfg_m.mesh_axes)
      with jax.set_mesh(mesh_m), nn_partitioning.axis_rules(cfg_m.logical_axis_rules):
        moe_m = muse_spark.MuseSparkMoE(cfg_m, mesh_m, rngs=nnx.Rngs(params=99))
        dst_flat = nnx.to_flat_state(nnx.state(moe_m))
        updated = []
        for path, dst_var in dst_flat:
          src_arr = np.asarray(ref_flat[path].get_value())
          dst_val = dst_var.get_value()
          shd = getattr(dst_val, "sharding", None)
          placed = jax.device_put(jnp.asarray(src_arr), shd) if shd is not None else jnp.asarray(src_arr)
          updated.append((path, dst_var.replace(placed)))
        nnx.update(moe_m, nnx.from_flat_state(updated))
        xb_np, probe_np, forced_np = batch_inputs[batch]
        ref_y, ref_grads, ref_dx, ref_y_forced = ref_outputs[batch]
        xb_m = jnp.asarray(xb_np)
        pr_m = jnp.asarray(probe_np)
        (_, y_m), (grads_m, dx_m) = eval_moe_and_grads(moe_m, xb_m, pr_m)
        np.testing.assert_allclose(np.asarray(y_m), np.asarray(ref_y), atol=1e-5, rtol=1e-5, err_msg=str(mesh_kw))
        np.testing.assert_allclose(np.asarray(dx_m), np.asarray(ref_dx), atol=1e-5, rtol=1e-5, err_msg=str(mesh_kw))
        for p_ref, p_m in zip(nnx.to_flat_state(ref_grads), nnx.to_flat_state(grads_m)):
          np.testing.assert_allclose(
              np.asarray(p_m[1].get_value()),
              np.asarray(p_ref[1].get_value()),
              atol=1e-4,
              rtol=1e-4,
              err_msg=f"{mesh_kw}:{p_ref[0]}",
          )
        if check_forced:
          y_m_forced = eval_moe_forced_fwd(moe_m, xb_m, jnp.asarray(forced_np))
          np.testing.assert_allclose(np.asarray(y_m_forced), np.asarray(ref_y_forced), atol=1e-5, rtol=1e-5)

  # Extended multi-mesh / divisible-batch single-device parity sweep; PR-time sharded MoE parity runs in
  # `test_moe_losses_expert_parallel_guard_and_sharded_grads` above (and pure EP runs in
  # `test_moe_small_buffer_overflow_keeps_every_token`).
  @pytest.mark.scheduled_only
  def test_moe_sharded_grads_extended_meshes(self):
    div_batch = max(2, jax.device_count())
    mesh_cases = [({}, div_batch, True)]
    if jax.device_count() >= 2 and jax.device_count() % 2 == 0:
      mesh_cases.append(
          ({"ici_fsdp_parallelism": jax.device_count() // 2, "ici_tensor_parallelism": 2}, div_batch, False)
      )
      mesh_cases.append(({"ici_fsdp_parallelism": jax.device_count() // 2, "ici_expert_parallelism": 2}, 3, True))
      mesh_cases.append(({"ici_fsdp_parallelism": jax.device_count() // 2, "ici_expert_parallelism": 2}, div_batch, True))
    if jax.device_count() >= 4 and EXPERTS % jax.device_count() == 0:
      mesh_cases.append(({"ici_expert_parallelism": jax.device_count()}, div_batch, True))
    self._assert_moe_sharded_parity_cases(mesh_cases)

  def test_moe_remat_none_fsdp_regathers_in_backward(self):
    """Under `remat_policy='none'`, FSDP expert weights re-gather in backward rather than staying live."""
    if jax.device_count() < 4 or jax.device_count() % 2 != 0:
      self.skipTest("Requires an even number >= 4 devices so FSDP >= 2 alongside TP/EP=2")
    fsdp = jax.device_count() // 2
    x_np = np.random.RandomState(51).randn(max(2, jax.device_count()), 4, EMB).astype(np.float32)
    pr_np = np.random.RandomState(52).randn(max(2, jax.device_count()), 4, EMB).astype(np.float32)

    @nnx.jit
    def eval_moe_and_grads(m, xin, pr):
      def loss_fn(mod, x_arg):
        out, _ = mod(x_arg)
        return jnp.sum(out * pr), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    for mesh_kw in (
        {"ici_fsdp_parallelism": fsdp, "ici_tensor_parallelism": 2},
        {"ici_fsdp_parallelism": fsdp, "ici_expert_parallelism": 2},
    ):
      results = {}
      ag_counts = {}
      for remat_policy in ("full", "none"):
        cfg_m = make_config(remat_policy=remat_policy, **mesh_kw)
        mesh_m = Mesh(maxtext_utils.create_device_mesh(cfg_m), cfg_m.mesh_axes)
        with jax.set_mesh(mesh_m), nn_partitioning.axis_rules(cfg_m.logical_axis_rules):
          moe_m = muse_spark.MuseSparkMoE(cfg_m, mesh_m, rngs=nnx.Rngs(params=53))
          xb_m = jnp.asarray(x_np)
          pr_m = jnp.asarray(pr_np)
          compiled = eval_moe_and_grads.lower(moe_m, xb_m, pr_m).compile()
          hlo_txt = compiled.as_text()
          ag_counts[remat_policy] = len(re.findall(r"\ball-gather(?:-start)?\(", hlo_txt))
          results[remat_policy] = compiled(moe_m, xb_m, pr_m)

      (_, y_full), (g_full, dx_full) = results["full"]
      (_, y_none), (g_none, dx_none) = results["none"]
      np.testing.assert_allclose(np.asarray(y_none), np.asarray(y_full), atol=1e-5, rtol=1e-5, err_msg=str(mesh_kw))
      np.testing.assert_allclose(np.asarray(dx_none), np.asarray(dx_full), atol=1e-5, rtol=1e-5, err_msg=str(mesh_kw))
      for p_f, p_n in zip(nnx.to_flat_state(g_full), nnx.to_flat_state(g_none)):
        np.testing.assert_allclose(
            np.asarray(p_n[1].get_value()),
            np.asarray(p_f[1].get_value()),
            atol=1e-5,
            rtol=1e-5,
            err_msg=f"{mesh_kw}:{p_f[0]}",
        )
      # Both `wi_0`/`wi_1`/`wo` must emit separate backward FSDP all-gathers (not CSE'd with forward) under `none`.
      self.assertGreaterEqual(
          ag_counts["none"],
          ag_counts["full"] + 3,
          f"Expected >= 3 extra backward FSDP all-gathers under remat_policy='none' for {mesh_kw}; "
          f"got none={ag_counts['none']}, full={ag_counts['full']}",
      )

  def test_moe_small_buffer_overflow_keeps_every_token(self):
    """A `ragged_buffer_factor` buffer that is too small for a shard's tokens must not change the result.

    With EP=4 (`num_experts=8`, `k=2`, `muse_spark_moe_num_token_chunks=2`) and every token forced onto shard 0's
    local experts `[0, 1]`, each chunk sends `1280` slots to shard 0 while `ragged_buffer_factor=1.5` allocates a
    `512`-row buffer (2 `while_loop` overflow iterations plus a 256-slot non-divisible tail per chunk, `1536` overflow
    slots total). Outputs and gradients (including `gate/kernel`) match the single-chunk full-buffer
    (`ragged_buffer_factor=-1`) run.
    """
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for the EP=4 overflow test.")
    seq = 320
    mesh_kw = {
        "num_experts": 8,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 4,
        "num_experts_per_tok": 2,
        "max_target_length": seq,
    }
    cfg_small = make_config(ragged_buffer_factor=1.5, muse_spark_moe_num_token_chunks=2, **mesh_kw)
    cfg_full = make_config(ragged_buffer_factor=-1.0, muse_spark_moe_num_token_chunks=1, **mesh_kw)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_small), cfg_small.mesh_axes)

    x_np = np.random.RandomState(170).randn(4, seq, EMB).astype(np.float32)
    probe_np = np.random.RandomState(171).randn(4, seq, EMB).astype(np.float32)
    forced_pair = np.broadcast_to(np.array([[[0, 1]]], dtype=np.int32), (4, seq, 2)).copy()

    @nnx.jit
    def eval_moe_and_grads(m, xin, pr, forced):
      def loss_fn(mod, x_arg):
        out, _ = mod(x_arg, forced_routed_experts=forced)
        return jnp.sum(out * pr), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_small.logical_axis_rules):
      moe_small = muse_spark.MuseSparkMoE(cfg_small, mesh, rngs=nnx.Rngs(params=172))
      moe_full = muse_spark.MuseSparkMoE(cfg_full, mesh, rngs=nnx.Rngs(params=173))
      nnx.update(moe_full, nnx.state(moe_small))
      xb, pr = jnp.asarray(x_np), jnp.asarray(probe_np)
      (_, y_small), (g_small, dx_small) = eval_moe_and_grads(moe_small, xb, pr, jnp.asarray(forced_pair))
      (_, y_full), (g_full, dx_full) = eval_moe_and_grads(moe_full, xb, pr, jnp.asarray(forced_pair))
      ov_small = int(np.sum(np.asarray(moe_small.moe_overflow_slots.get_value()[-1])))
      ov_full = int(np.sum(np.asarray(moe_full.moe_overflow_slots.get_value()[-1])))

    # Per chunk: 1280 slots reach shard 0, 512 fit in buffer -> 2 overflow iterations + 256 tail = 768 overflow/chunk
    # x 2 chunks = 1536.
    self.assertEqual(ov_small, 1536)
    self.assertEqual(ov_full, 0)
    y_small_np, y_full_np = np.asarray(y_small), np.asarray(y_full)
    # Every batch row gets its MoE output, including the rows whose slots did not fit in the buffer.
    for row in range(4):
      self.assertGreater(float(np.max(np.abs(y_small_np[row]))), 1e-3)
    np.testing.assert_allclose(y_small_np, y_full_np, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_small), np.asarray(dx_full), atol=1e-5, rtol=1e-5)
    for p_full, p_small in zip(nnx.to_flat_state(g_full), nnx.to_flat_state(g_small)):
      np.testing.assert_allclose(
          np.asarray(p_small[1].get_value()),
          np.asarray(p_full[1].get_value()),
          atol=1e-4,
          rtol=1e-4,
          err_msg=str(p_full[0]),
      )

  def test_moe_token_chunks_match_single_chunk(self):
    """`muse_spark_moe_num_token_chunks` changes the schedule of the expert-parallel collectives, not the result."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for FSDP=2 x EP=2.")
    mesh_kw = {"ici_fsdp_parallelism": 2, "ici_expert_parallelism": 2}
    cfg_one = make_config(**mesh_kw)
    cfg_two = make_config(muse_spark_moe_num_token_chunks=2, **mesh_kw)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_one), cfg_one.mesh_axes)
    x = jnp.asarray(np.random.RandomState(80).randn(4, 4, EMB), dtype=jnp.float32)
    probe = jnp.asarray(np.random.RandomState(81).randn(4, 4, EMB), dtype=jnp.float32)

    @nnx.jit
    def eval_moe_and_grads(m, xin):
      def loss_fn(mod, x_arg):
        out, _ = mod(x_arg)
        return jnp.sum(out * probe), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_one.logical_axis_rules):
      moe_one = muse_spark.MuseSparkMoE(cfg_one, mesh, rngs=nnx.Rngs(params=82))
      moe_two = muse_spark.MuseSparkMoE(cfg_two, mesh, rngs=nnx.Rngs(params=83))
      nnx.update(moe_two, nnx.state(moe_one))
      (_, y_one), (g_one, dx_one) = eval_moe_and_grads(moe_one, x)
      (_, y_two), (g_two, dx_two) = eval_moe_and_grads(moe_two, x)

      # The chunk count must divide the per-device token count (1 batch row x 4 tokens per device here).
      moe_bad = muse_spark.MuseSparkMoE(
          make_config(muse_spark_moe_num_token_chunks=3, **mesh_kw), mesh, rngs=nnx.Rngs(params=84)
      )
      with self.assertRaisesRegex(ValueError, "muse_spark_moe_num_token_chunks"):
        moe_bad(x)

    np.testing.assert_allclose(np.asarray(y_two), np.asarray(y_one), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dx_two), np.asarray(dx_one), atol=1e-5, rtol=1e-5)
    for p_one, p_two in zip(nnx.to_flat_state(g_one), nnx.to_flat_state(g_two)):
      np.testing.assert_allclose(
          np.asarray(p_two[1].get_value()),
          np.asarray(p_one[1].get_value()),
          atol=1e-4,
          rtol=1e-4,
          err_msg=str(p_one[0]),
      )

  def test_tpu7x_256_chip_training_flags_and_mesh_preset(self):
    """The 256-chip TPU v7x training flags parse, and their mesh puts EP on the z ring, FSDP on (x, y, core)."""
    devices = [
        types.SimpleNamespace(id=idx, coords=(x, y, z), core_on_chip=core, process_index=0, platform="tpu")
        for idx, (x, y, z, core) in enumerate(
            (x, y, z, core) for x in range(4) for y in range(8) for z in range(8) for core in range(2)
        )
    ]
    cfg = make_config(compile_topology="tpu7x-512", compile_topology_num_slices=1, **TPU7X_256_TRAINING_FLAGS)
    self.assertEqual(cfg.num_target_devices, 512)
    self.assertEqual(cfg.custom_mesh, "ep8_z_fsdp64_xycore")
    mesh = maxtext_utils.create_device_mesh(cfg, devices)
    axes = list(cfg.mesh_axes)
    fsdp_axis, expert_axis = axes.index("fsdp"), axes.index("expert")
    self.assertEqual(mesh.shape[fsdp_axis], 64)
    self.assertEqual(mesh.shape[expert_axis], 8)
    self.assertEqual(len({d.id for d in mesh.flat}), 512)
    by_position = np.moveaxis(mesh, (fsdp_axis, expert_axis), (0, 1)).reshape(64, 8)
    for fsdp_idx in range(64):
      for expert_idx in range(8):
        dev = by_position[fsdp_idx, expert_idx]
        self.assertEqual(dev.coords[2], expert_idx)
        self.assertEqual((dev.coords[0] * 8 + dev.coords[1]) * 2 + dev.core_on_chip, fsdp_idx)

    # Non-zero-origin subslice coordinates normalize cleanly across smaller topologies.
    subslice_devices = [
        types.SimpleNamespace(id=idx, coords=(x, y, z), core_on_chip=core, process_index=0, platform="tpu")
        for idx, (x, y, z, core) in enumerate(
            (x, y, z, core) for x in range(4, 6) for y in range(8, 10) for z in range(8, 10) for core in range(2)
        )
    ]
    cfg_sub = make_config(custom_mesh="ep8_z_fsdp64_xycore", ici_fsdp_parallelism=8, ici_expert_parallelism=2)
    sub_mesh = maxtext_utils.create_device_mesh(cfg_sub, subslice_devices)
    self.assertEqual(sub_mesh.shape[fsdp_axis], 8)
    self.assertEqual(sub_mesh.shape[expert_axis], 2)

    # Missing `coords`, mismatched topologies, or incompatible mesh flags raise ValueError explicitly.
    bad_coords = [types.SimpleNamespace(id=i, coords=None, core_on_chip=0, process_index=0) for i in range(16)]
    with self.assertRaisesRegex(ValueError, "missing 3D torus `coords`"):
      maxtext_utils.create_device_mesh(cfg_sub, bad_coords)
    cfg_bad_topo = make_config(custom_mesh="ep8_z_fsdp64_xycore", ici_fsdp_parallelism=4, ici_expert_parallelism=4)
    with self.assertRaisesRegex(ValueError, "Mesh spec gives"):
      maxtext_utils.create_device_mesh(cfg_bad_topo, subslice_devices)
    for bad_flag, bad_val, pattern in (
        ("allow_split_physical_axes", True, "allow_split_physical_axes"),
        ("optimize_mesh_for_tpu_v6e", True, "optimize_mesh_for_tpu_v6e"),
        ("mesh_ring_axis", "fsdp", "mesh_ring_axis"),
        ("use_lineage", True, "use_lineage"),
    ):
      extra_kw = {"hardware": "tpu"} if bad_flag == "mesh_ring_axis" else {}
      with self.assertRaisesRegex(ValueError, pattern):
        make_config(
            compile_topology="tpu7x-512",
            compile_topology_num_slices=1,
            **{**TPU7X_256_TRAINING_FLAGS, **extra_kw, bad_flag: bad_val},
        )
    cfg_unknown_mesh = make_config(custom_mesh="unknown_preset", ici_fsdp_parallelism=8, ici_expert_parallelism=2)
    with self.assertRaisesRegex(ValueError, "Unknown or unsupported custom_mesh"):
      maxtext_utils.create_device_mesh(cfg_unknown_mesh, subslice_devices)

    # Verify `M_MOE_COMBINED` and `M_PRE_EXPERT_NORM` environment variable overrides work via `base.yml`.
    from unittest import mock  # pylint: disable=import-outside-toplevel

    with mock.patch.dict(os.environ, {"M_MOE_COMBINED": "device", "M_PRE_EXPERT_NORM": "offload"}):
      cfg_env = make_config(remat_policy="custom")
    self.assertEqual(cfg_env.moe_combined, "device")
    self.assertEqual(cfg_env.pre_expert_norm, "offload")

  def test_moe_ep_sequence_axis_sharding_matches_single_device(self):
    """When `logical_axis_rules` shards sequence along the EP axis, tokens are gathered rather than `psum`-ed."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for EP=4 sequence-sharded test.")
    seq_ep_rules = [
        ("activation_batch", ()),
        ("activation_norm_length", "expert"),
        ("exp", "expert"),
    ]
    cfg_ref = make_config(ici_fsdp_parallelism=1, ici_expert_parallelism=1)
    cfg_seq_ep = make_config(
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=4,
        logical_axis_rules=seq_ep_rules,
    )
    mesh_ref = Mesh(maxtext_utils.create_device_mesh(cfg_ref, jax.devices()[:1]), cfg_ref.mesh_axes)
    mesh_ep = Mesh(maxtext_utils.create_device_mesh(cfg_seq_ep), cfg_seq_ep.mesh_axes)
    x_np = np.random.RandomState(190).randn(1, 4, EMB).astype(np.float32)
    pr_np = np.random.RandomState(193).randn(1, 4, EMB).astype(np.float32)

    @nnx.jit
    def eval_moe_and_grads(m, xin, pr):
      def loss_fn(mod, x_arg):
        out, _ = mod(x_arg)
        return jnp.sum(out * pr), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    with jax.set_mesh(mesh_ref), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      moe_ref = muse_spark.MuseSparkMoE(cfg_ref, mesh_ref, rngs=nnx.Rngs(params=191))
      ref_flat = dict(nnx.to_flat_state(nnx.state(moe_ref)))
      rep_shd = jax.sharding.NamedSharding(mesh_ref, jax.sharding.PartitionSpec())
      x_ref = jax.device_put(jnp.asarray(x_np), rep_shd)
      pr_ref = jax.device_put(jnp.asarray(pr_np), rep_shd)
      (_, y_ref), (g_ref, dx_ref) = eval_moe_and_grads(moe_ref, x_ref, pr_ref)

    with jax.set_mesh(mesh_ep), nn_partitioning.axis_rules(cfg_seq_ep.logical_axis_rules):
      moe_ep = muse_spark.MuseSparkMoE(cfg_seq_ep, mesh_ep, rngs=nnx.Rngs(params=192))
      updated = []
      for path, dst_var in nnx.to_flat_state(nnx.state(moe_ep)):
        src_arr = np.asarray(ref_flat[path].get_value())
        shd = getattr(dst_var.get_value(), "sharding", None)
        placed = jax.device_put(jnp.asarray(src_arr), shd) if shd is not None else jnp.asarray(src_arr)
        updated.append((path, dst_var.replace(placed)))
      nnx.update(moe_ep, nnx.from_flat_state(updated))
      seq_shd = jax.sharding.NamedSharding(mesh_ep, jax.sharding.PartitionSpec(None, "expert", None))
      x_ep = jax.device_put(jnp.asarray(x_np), seq_shd)
      pr_ep = jax.device_put(jnp.asarray(pr_np), seq_shd)
      (_, y_ep), (g_ep, dx_ep) = eval_moe_and_grads(moe_ep, x_ep, pr_ep)

    np.testing.assert_allclose(np.asarray(y_ep), np.asarray(y_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_ep), np.asarray(dx_ref), atol=1e-4, rtol=1e-4)
    for (path, ref_var), (_, ep_var) in zip(nnx.to_flat_state(g_ref), nnx.to_flat_state(g_ep)):
      np.testing.assert_allclose(
          np.asarray(ep_var.get_value()),
          np.asarray(ref_var.get_value()),
          atol=1e-4,
          rtol=1e-4,
          err_msg=str(path),
      )

  def _build_compact_scanned_and_unscanned_models(self):
    """Builds compact 1-device unscanned and scanned Muse-Spark models with identical weights."""
    num_layers = 4
    vocab = 32
    decoder_kw = {
        "base_num_decoder_layers": num_layers,
        "inhomogeneous_layer_cycle_interval": 2,
        "first_num_dense_layers": 1,
        "base_emb_dim": 16,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 1,
        "head_dim": 8,
        "base_mlp_dim": 32,
        "moe_expert_input_dim": 16,
        "base_moe_mlp_dim": 16,
        "sliding_window_size": 2,
        "vocab_size": vocab,
        "max_target_length": 4,
        "return_routed_experts": True,
    }
    cfg_u = make_config(scan_layers=False, **decoder_kw)
    cfg_s = make_config(scan_layers=True, **decoder_kw)
    mesh = self.single_mesh
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      mu = model_creation_utils.from_config(cfg_u, mesh=mesh, rngs=nnx.Rngs(params=50, dropout=51))
      ms = model_creation_utils.from_config(cfg_s, mesh=mesh, rngs=nnx.Rngs(params=52, dropout=53))
      copy_unscanned_to_scanned(mu, ms, cfg_s)
    return cfg_u, cfg_s, mu, ms, num_layers, vocab

  def test_scanned_vs_unscanned_decoder_get_layers_and_kv_caches(self):
    cfg_u, cfg_s, mu, ms, num_layers, vocab = self._build_compact_scanned_and_unscanned_models()
    self.assertEqual(muse_spark.scan_layout(cfg_s), (2, 1))
    self.assertEqual(
        ms.decoder.get_layers(),
        [ms.decoder.layers_0, ms.decoder.layers_1, ms.decoder.scanned_blocks],
    )

    mesh = self.single_mesh
    dev0 = mesh.devices.flat[0]

    batch, seq = 1, 4
    ids = jax.device_put(jnp.asarray(np.random.RandomState(60).randint(1, vocab, (batch, seq)), dtype=jnp.int32), dev0)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq)), dev0)
    seg = jax.device_put(jnp.ones((batch, seq), dtype=jnp.int32), dev0)
    probe = jax.device_put(jnp.asarray(np.random.RandomState(61).randn(batch, seq, vocab), dtype=jnp.float32), dev0)

    @nnx.jit
    def eval_decoder_and_grads(mod):
      def model_loss(m):
        logits, _, _, routed = m.decoder(
            shared_embedding=m.token_embedder,
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.sum(logits * probe), (logits, routed)

      return nnx.value_and_grad(model_loss, has_aux=True)(mod)

    @nnx.jit
    def eval_fwd(mod):
      return mod(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, enable_dropout=False)

    @nnx.jit
    def eval_kv(mod, kvs):
      logits = mod(
          decoder_input_tokens=ids,
          decoder_positions=pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
          kv_caches=kvs,
      )
      return logits, kvs

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      (_, (logits_u, routed_u)), grads_u = eval_decoder_and_grads(mu)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
      (_, (logits_s, routed_s)), grads_s = eval_decoder_and_grads(ms)

    def assert_grad_close(actual_var, expected_var, name: str):
      actual = np.asarray(actual_var, dtype=np.float32)
      expected = np.asarray(expected_var, dtype=np.float32)
      scale = float(np.max(np.abs(expected)))
      self.assertGreater(scale, 0.0, f"Zero gradient for {name}")
      self.assertLess(float(np.linalg.norm(actual - expected) / np.linalg.norm(expected)), 1e-4, name)
      np.testing.assert_allclose(actual, expected, atol=1e-4 * scale, rtol=1e-3, err_msg=name)

    np.testing.assert_allclose(logits_s, logits_u, atol=1e-5, rtol=1e-5)
    self.assertEqual(routed_s.shape, (num_layers - 1, batch * seq, TOPK))
    np.testing.assert_array_equal(np.asarray(routed_s), np.asarray(routed_u))
    assert_grad_close(
        grads_s.token_embedder.embedding.get_value(),
        grads_u.token_embedder.embedding.get_value(),
        "token_embedder",
    )
    assert_grad_close(
        grads_s.decoder.logits_dense.kernel.get_value(),
        grads_u.decoder.logits_dense.kernel.get_value(),
        "logits_dense",
    )
    for sub_id in range(cfg_s.inhomogeneous_layer_cycle_interval):
      u_flat = dict(nnx.to_flat_state(getattr(grads_u.decoder, f"layers_{2 + sub_id}")))
      s_flat = dict(nnx.to_flat_state(getattr(grads_s.decoder.scanned_blocks, f"layers_{sub_id}")))
      for path, u_var in u_flat.items():
        s_sliced = np.take(np.asarray(s_flat[path].get_value()), 0, axis=cfg_s.param_scan_axis)
        assert_grad_close(s_sliced, u_var.get_value(), f"scanned_sub_{sub_id}/{path}")

    # Verify external `kv_caches` threading through prefix + scanned cycles (returning the mutated `kvs` list from
    # `@nnx.jit`), and mutual exclusion with forced routing.
    kv_list = [jax.device_put(jnp.array([float(i)], dtype=jnp.float32), dev0) for i in range(num_layers)]
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
      logits_kv, kv_out = eval_kv(ms, kv_list)
    np.testing.assert_allclose(logits_kv, logits_s, atol=1e-5, rtol=1e-5)
    self.assertEqual(len(kv_out), num_layers)
    for i in range(num_layers):
      np.testing.assert_array_equal(np.asarray(kv_out[i]), np.array([float(i)], dtype=np.float32))

    forced = jax.device_put(jnp.zeros((batch, seq, num_layers, TOPK), dtype=jnp.int32), dev0)
    with self.assertRaises(NotImplementedError):
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
        ms(
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            enable_dropout=False,
            kv_caches=kv_list,
            forced_routed_experts=forced,
        )

    # Verify `remat_policy_override="none"` disables remat cleanly in `_apply_muse_spark_scanned_blocks` (`kv_caches=None`).
    ms.decoder.remat_policy_override = "none"
    try:
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
        logits_no_remat = eval_fwd(ms)
      np.testing.assert_allclose(logits_no_remat, logits_s, atol=1e-5, rtol=1e-5)
    finally:
      ms.decoder.remat_policy_override = None

  def test_scanned_vs_unscanned_decoder_forced_routing(self):
    """Verifies scanned-vs-unscanned forced routing with layer-dependent IDs and `-1` sentinels at PR time."""
    cfg_u, cfg_s, mu, ms, num_layers, vocab = self._build_compact_scanned_and_unscanned_models()
    mesh = self.single_mesh
    dev0 = mesh.devices.flat[0]
    batch, seq = 1, 4
    ids = jax.device_put(jnp.asarray(np.random.RandomState(60).randint(1, vocab, (batch, seq)), dtype=jnp.int32), dev0)
    pos = jax.device_put(jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq)), dev0)
    seg = jax.device_put(jnp.ones((batch, seq), dtype=jnp.int32), dev0)
    # Distinct per-layer expert pairs `[l % 4, (l + 1) % 4]` catch per-sublayer slicing and prefix-offset bugs in
    # `MuseSparkScannableBlock`.
    layer_ids = jnp.arange(num_layers, dtype=jnp.int32)
    forced_pair = jnp.stack([layer_ids % EXPERTS, (layer_ids + 1) % EXPERTS], axis=-1)
    forced = jnp.broadcast_to(forced_pair[None, None, :, :], (batch, seq, num_layers, TOPK))
    forced = jax.device_put(forced.at[:, -1:, :, :].set(-1), dev0)

    @nnx.jit
    def eval_forced(mod, forced_ids):
      return mod(
          decoder_input_tokens=ids,
          decoder_positions=pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
          forced_routed_experts=forced_ids,
      )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_u.logical_axis_rules):
      logits_forced_u = eval_forced(mu, forced)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_s.logical_axis_rules):
      logits_forced_s = eval_forced(ms, forced)
    self.assertTrue(np.all(np.isfinite(np.asarray(logits_forced_s))))
    np.testing.assert_allclose(logits_forced_s, logits_forced_u, atol=1e-5, rtol=1e-5)

  def test_muon_dimension_numbers_full_config_tflops_and_pipeline_rejection(self):
    cfg_s = make_config(scan_layers=True, base_num_decoder_layers=10, first_num_dense_layers=1, opt_type="muon")
    _, abstract_ms = model_creation_utils.create_nnx_abstract_model(cfg_s, mesh=self.mesh)
    mdn_tree = nnx.to_pure_dict(muon_utils.get_muon_weight_dimension_numbers(abstract_ms, cfg_s))["decoder"]

    # Both unrolled prefix and 2D scanned `MuseSparkResidualGate.gate` vectors must be excluded (`None` -> AdamW).
    self.assertIsNone(mdn_tree["layers_0"]["post_attention_residual_gate"]["gate"])
    self.assertIsNone(mdn_tree["layers_0"]["post_feedforward_residual_gate"]["gate"])
    self.assertIsNone(mdn_tree["scanned_blocks"]["layers_0"]["post_attention_residual_gate"]["gate"])
    self.assertIsNone(mdn_tree["scanned_blocks"]["layers_0"]["post_feedforward_residual_gate"]["gate"])

    # Both 3D unscanned and 4D scanned `MuseSparkAttention.gate_proj` must use head-aware axes `((0,), (-2, -1))`.
    for attn_mdn in (
        mdn_tree["layers_0"]["self_attention"]["gate_proj"]["kernel"],
        mdn_tree["scanned_blocks"]["layers_0"]["self_attention"]["gate_proj"]["kernel"],
    ):
      self.assertIsNotNone(attn_mdn)
      self.assertEqual(tuple(attn_mdn.reduction_axis), (0,))
      self.assertEqual(tuple(attn_mdn.output_axis), (-2, -1))

    # Full `muse-spark-816b-a42b.yml` loads (including `attention="flash"` without `override_model_config=True`)
    # and computes positive analytical training TFLOPs.
    cfg_816b = pyconfig.initialize(
        ["", BASE_CONFIG],
        model_name="muse-spark-816b-a42b",
        attention="flash",
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    total_tflops, qw_tflops, att_tflops = maxtext_utils.calculate_tflops_training_per_device(cfg_816b, log=False)
    self.assertGreater(qw_tflops, 0.0)
    self.assertGreater(att_tflops, 0.0)
    self.assertAlmostEqual(total_tflops, qw_tflops + att_tflops, places=5)

    # Enabling pipeline parallelism or constant-global-batch MoE padding is rejected.
    with self.assertRaisesRegex(ValueError, "muse_spark does not support pipeline parallelism"):
      make_config(ici_pipeline_parallelism=2, num_layers_per_pipeline_stage=1)
    with self.assertRaisesRegex(ValueError, "decoder_block=muse_spark"):
      make_config(
          elastic_simulate_job_devices=8,
          elastic_global_batch_size_mode="constant_padded",
          dataset_type="synthetic",
      )

    # `RLConfig` mirrors the Muse Spark guards, and `Decoder` catches pipeline parallelism without `MaxTextConfig`.
    rl_base = {
        "model_name": "muse-spark-816b-a42b",
        "decoder_block": "muse_spark",
        "tokenizer_path": "meta-models/Muse-Spark-Open-816B-A42B",
        "num_experts": EXPERTS,
        "routed_bias": True,
    }
    with self.assertRaisesRegex(ValueError, "muse_spark does not support pipeline parallelism"):
      config_types.RLConfig(**rl_base, ici_pipeline_parallelism=2)
    with self.assertRaisesRegex(ValueError, "not supported with 'explicit' sharding"):
      config_types.RLConfig(**rl_base, shard_mode="explicit")
    with self.assertRaisesRegex(ValueError, "Loss-free load balancing is only supported"):
      config_types.RLConfig(**rl_base, routed_bias_update_rate=0.001)
    cfg_no_flag = make_config()
    object.__setattr__(cfg_no_flag, "using_pipeline_parallelism", False)
    object.__setattr__(cfg_no_flag, "ici_pipeline_parallelism", 2)
    with self.assertRaisesRegex(ValueError, "muse_spark does not support pipeline parallelism"):
      model_creation_utils.create_nnx_abstract_model(cfg_no_flag, mesh=self.mesh)

  def test_moe_overflow_fsdp_pregather_bf16_accum_and_diloco_axes(self):
    """Verifies chunk-0 FSDP pre-gather outside `while`, `float32` overflow accumulation, `diloco` `pmax`, and guards."""
    from unittest import mock  # pylint: disable=import-outside-toplevel

    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for FSDP=2 x EP=2 and DiLoCo=2 x EP=2 overflow tests.")

    # 1. TPU `dtype=float32` EP is rejected early with a clear ValueError.
    cfg_f32_ep = make_config(dtype="float32", ici_fsdp_parallelism=1, ici_expert_parallelism=2)
    mesh_ep2 = Mesh(maxtext_utils.create_device_mesh(cfg_f32_ep, jax.devices()[:2]), cfg_f32_ep.mesh_axes)
    with jax.set_mesh(mesh_ep2), nn_partitioning.axis_rules(cfg_f32_ep.logical_axis_rules):
      moe_f32 = muse_spark.MuseSparkMoE(cfg_f32_ep, mesh_ep2, rngs=nnx.Rngs(params=301))
      with mock.patch.object(muse_spark, "_mesh_is_tpu", return_value=True):
        with self.assertRaisesRegex(ValueError, "16-bit activation dtype"):
          moe_f32(jnp.zeros((2, 8, EMB), dtype=jnp.float32))

    # Sanity-check the transitive HLO parser catches collectives inside `%wide.region_...` and nested `calls=%...`.
    synthetic_hlo = """
%nested_sub.1 (p: f32[]) -> f32[] {
  ROOT %rs = f32[] reduce-scatter-start(p), dimensions={0}
}
%wide.region_71.91_spmd.clone (a: f32[]) -> f32[] {
  ROOT %c = f32[] call(a), to_apply=%nested_sub.1
}
ENTRY %main.2 (x: f32[]) -> f32[] {
  ROOT %w = f32[] while(x), condition=%cond.0, body=%wide.region_71.91_spmd.clone
}
"""
    syn_visited, syn_violations = _collect_while_body_collectives(synthetic_hlo)
    self.assertEqual(syn_visited, {"wide.region_71.91_spmd.clone", "nested_sub.1"})
    self.assertEqual(len(syn_violations), 1)

    # 2. Odd-128 `bfloat16` (`128 % 256 != 0`) falls back cleanly to 2D and matches `ragged_buffer_factor=-1`
    #    on `FSDP=2 x EP=2` with `weight_dtype="bfloat16"` and `chunks=2` (non-divisible tail overflow: 640 slots
    #    per FSDP shard/chunk vs 512 buffer, including `post_expert_norm.scale` grad), and compiled HLO keeps all
    #    FSDP collectives outside `while` bodies.
    seq = 320
    bf16_kw = {
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
        "moe_expert_input_dim": 128,
        "base_moe_mlp_dim": 128,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "max_target_length": seq,
    }
    cfg_full = make_config(ragged_buffer_factor=-1.0, muse_spark_moe_num_token_chunks=1, **bf16_kw)
    mesh_fsdp_ep = Mesh(maxtext_utils.create_device_mesh(cfg_full), cfg_full.mesh_axes)
    x_bf16 = jnp.asarray(np.random.RandomState(302).randn(4, seq, EMB), dtype=jnp.bfloat16)
    pr_bf16 = jnp.asarray(np.random.RandomState(303).randn(4, seq, EMB), dtype=jnp.bfloat16)
    forced_ov = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, seq, 2))

    @nnx.jit
    def run_bf16_and_grad(m, xin):
      def loss_fn(mod, xa):
        out, _ = mod(xa, forced_routed_experts=forced_ov)
        return jnp.mean(out.astype(jnp.float32) * pr_bf16.astype(jnp.float32)), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    with jax.set_mesh(mesh_fsdp_ep), nn_partitioning.axis_rules(cfg_full.logical_axis_rules):
      m_full = muse_spark.MuseSparkMoE(cfg_full, mesh_fsdp_ep, rngs=nnx.Rngs(params=305))
      (_, y_fl), (g_fl, dx_fl) = run_bf16_and_grad(m_full, x_bf16)

      cfg_ov = make_config(ragged_buffer_factor=0.5, muse_spark_moe_num_token_chunks=2, **bf16_kw)
      m_ov = muse_spark.MuseSparkMoE(cfg_ov, mesh_fsdp_ep, rngs=nnx.Rngs(params=304))
      nnx.update(m_ov, nnx.state(m_full))

      compiled_ov = run_bf16_and_grad.lower(m_ov, x_bf16).compile()
      _assert_no_while_body_collectives(self, compiled_ov.as_text())

      (_, y_ov), (g_ov, dx_ov) = compiled_ov(m_ov, x_bf16)
      ov_bf16 = int(np.sum(np.asarray(m_ov.moe_overflow_slots.get_value()[-1])))
      # Per FSDP shard, each chunk sends 640 slots to EP shard 0 with a 512-row buffer -> 128 overflow/chunk
      # x 2 chunks x 2 FSDP shards = 512.
      self.assertEqual(ov_bf16, 512)
      np.testing.assert_allclose(np.asarray(y_ov, np.float32), np.asarray(y_fl, np.float32), atol=1.5e-2, rtol=1.5e-2)
      for actual_arr, expect_arr in (
          (dx_ov, dx_fl),
          (g_ov.wi_0.get_value(), g_fl.wi_0.get_value()),
          (g_ov.wi_1.get_value(), g_fl.wi_1.get_value()),
          (g_ov.wo.get_value(), g_fl.wo.get_value()),
          (g_ov.post_expert_norm.scale.get_value(), g_fl.post_expert_norm.scale.get_value()),
      ):
        actual_g = np.asarray(actual_arr, np.float32)
        expect_g = np.asarray(expect_arr, np.float32)
        scale_g = max(float(np.max(np.abs(expect_g))), 1e-6)
        self.assertGreater(float(np.linalg.norm(expect_g)), 0.0)
        self.assertLessEqual(float(np.linalg.norm(actual_g - expect_g) / np.linalg.norm(expect_g)), 2e-2)
        np.testing.assert_allclose(actual_g, expect_g, atol=2e-2 * scale_g, rtol=3e-2)

    # 3. `ici_diloco_parallelism=2, ici_expert_parallelism=2` forward `pmax` does NOT reduce across `diloco`
    #    (no 4-device `[0, 1, 2, 3]` `all_reduce` in forward StableHLO).
    cfg_diloco = make_config(
        ici_fsdp_parallelism=1,
        ici_diloco_parallelism=2,
        ici_expert_parallelism=2,
        ragged_buffer_factor=0.5,
        max_target_length=256,
    )
    mesh_diloco = Mesh(maxtext_utils.create_device_mesh(cfg_diloco), cfg_diloco.mesh_axes)

    @nnx.jit
    def fwd_diloco(m, xin):
      out, _ = m(xin)
      return out

    with jax.set_mesh(mesh_diloco), nn_partitioning.axis_rules(cfg_diloco.logical_axis_rules):
      m_diloco = muse_spark.MuseSparkMoE(cfg_diloco, mesh_diloco, rngs=nnx.Rngs(params=306))
      fwd_mlir = fwd_diloco.lower(m_diloco, jax.ShapeDtypeStruct((4, 256, EMB), jnp.float32)).as_text()
    ar_lines = [line for line in fwd_mlir.splitlines() if "stablehlo.all_reduce" in line]
    self.assertTrue(ar_lines, "Expected at least one `stablehlo.all_reduce` in forward StableHLO")
    for line in ar_lines:
      self.assertIn('name = "expert"', line)
      self.assertNotIn("dense<[[0, 1, 2, 3]]>", line)
      self.assertNotIn('name = "diloco"', line)

  def test_moe_tokamax_gmm_v2_dispatch_and_fallback(self):
    """Verifies MuseSparkMoE routes gmm_v2/tgmm_v2 through upstream Tokamax and falls back on tokamax==0.0.12."""
    from unittest import mock  # pylint: disable=import-outside-toplevel

    if jax.device_count() < 2:
      self.skipTest("Needs >= 2 devices for EP=2 dispatch test.")

    def _fake_gmm(lhs, rhs, *, preferred_element_type=None, transpose_rhs=False, out_is_3d=False, **kwargs):
      del kwargs
      n_dim = rhs.shape[1] if transpose_rhs else rhs.shape[2]
      out_shape = (lhs.shape[0], n_dim // 128, 128) if out_is_3d else (lhs.shape[0], n_dim)
      return jnp.zeros(out_shape, dtype=preferred_element_type or lhs.dtype)

    def _fake_tgmm(lhs, rhs, *, num_actual_groups, preferred_element_type=None, **kwargs):
      del kwargs
      k_dim = lhs.shape[1] * lhs.shape[2] if lhs.ndim == 3 else lhs.shape[1]
      n_dim = rhs.shape[1] * rhs.shape[2] if rhs.ndim == 3 else rhs.shape[1]
      return jnp.zeros((num_actual_groups, k_dim, n_dim), dtype=preferred_element_type or rhs.dtype)

    class _FakeUpstreamTileSizes:

      def __init__(self, tile_m, tile_k, tile_n, bucket_base):
        self.tile_m = tile_m
        self.tile_k = tile_k
        self.tile_n = tile_n
        self.bucket_base = bucket_base

    for ep, dim, heuristic in ((1, 128, False), (2, 256, False), (2, 256, True)):
      cfg = make_config(
          hardware="tpu",
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_gmm_v2_heuristic_tiling=heuristic,
          dtype="bfloat16",
          weight_dtype="bfloat16",
          base_emb_dim=dim,
          moe_expert_input_dim=dim,
          base_moe_mlp_dim=dim,
          num_experts=4,
          num_experts_per_tok=2,
          ici_fsdp_parallelism=1,
          ici_expert_parallelism=ep,
          ragged_buffer_factor=-1.0,
          muse_spark_moe_num_token_chunks=1,
          max_target_length=64,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg, jax.devices()[:ep]), cfg.mesh_axes)
      x_in = jnp.zeros((ep, 64, dim), dtype=jnp.bfloat16)

      def _trace_fwd_bwd(m_obj, x_arr):
        def _loss_and_grad(mod_in, xa):
          def loss_fn(m, x_in_arg):
            out, _ = m(x_in_arg)
            return jnp.sum(out.astype(jnp.float32))

          return nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod_in, xa)

        nnx.eval_shape(_loss_and_grad, m_obj, x_arr)

      fuser = mock.Mock(
          gmm_v2_fusible=mock.Mock(side_effect=_fake_gmm),
          tgmm_v2_fusible=mock.Mock(side_effect=_fake_tgmm),
      )
      up_gmm = mock.Mock(gmm_v2=mock.Mock(side_effect=_fake_gmm), TileSizes=_FakeUpstreamTileSizes)
      up_tgmm = mock.Mock(tgmm_v2=mock.Mock(side_effect=_fake_tgmm))
      fusion = mock.Mock(fuse=lambda f: f)
      fake_tpu_info = mock.create_autospec(muse_spark.megablox_ops.pltpu.TpuInfo, instance=True)
      fake_tpu_info.vmem_capacity_bytes = 64 * 1024 * 1024
      fake_tpu_info.num_sublanes = 8
      fake_tpu_info.get_sublane_tiling.return_value = 16

      with (
          jax.set_mesh(mesh),
          nn_partitioning.axis_rules(cfg.logical_axis_rules),
          mock.patch.object(muse_spark, "_mesh_is_tpu", return_value=True),
          mock.patch.object(
              muse_spark.megablox_ops.pltpu,
              "get_tpu_info",
              autospec=True,
              return_value=fake_tpu_info,
          ),
      ):
        mod = muse_spark.MuseSparkMoE(cfg, mesh, rngs=nnx.Rngs(params=401 + ep + int(heuristic)))
        with (
            mock.patch.object(muse_spark.megablox_ops, "gmm_fuser", fuser),
            mock.patch.object(muse_spark.megablox_ops, "tokamax_gmm_v2", up_gmm),
            mock.patch.object(muse_spark.megablox_ops, "tokamax_tgmm_v2", up_tgmm),
            mock.patch.object(muse_spark.megablox_ops, "op_fusion", fusion),
            mock.patch.object(muse_spark.megablox_ops.gmm_v2, "gmm_v2", side_effect=_fake_gmm) as fork_gmm,
            mock.patch.object(muse_spark.megablox_ops.tgmm_v2, "tgmm_v2", side_effect=_fake_tgmm) as fork_tgmm,
        ):
          _trace_fwd_bwd(mod, x_in)
          fork_gmm.assert_not_called()
          fork_tgmm.assert_not_called()
          self.assertGreater(up_gmm.gmm_v2.call_count + fuser.gmm_v2_fusible.call_count, 0)
          self.assertGreater(up_tgmm.tgmm_v2.call_count + fuser.tgmm_v2_fusible.call_count, 0)
          if ep == 2 and not heuristic:
            self.assertGreater(fuser.gmm_v2_fusible.call_count, 0)
            self.assertGreater(fuser.tgmm_v2_fusible.call_count, 0)

        with (
            mock.patch.object(muse_spark.megablox_ops, "gmm_fuser", None),
            mock.patch.object(muse_spark.megablox_ops, "tokamax_gmm_v2", None),
            mock.patch.object(muse_spark.megablox_ops, "tokamax_tgmm_v2", None),
            mock.patch.object(muse_spark.megablox_ops, "op_fusion", None),
            mock.patch.object(muse_spark.megablox_ops.gmm_v2, "gmm_v2", side_effect=_fake_gmm) as fork_gmm,
            mock.patch.object(muse_spark.megablox_ops.tgmm_v2, "tgmm_v2", side_effect=_fake_tgmm) as fork_tgmm,
        ):
          _trace_fwd_bwd(mod, x_in)
          self.assertGreater(fork_gmm.call_count, 0)
          self.assertGreater(fork_tgmm.call_count, 0)


@pytest.mark.tpu_only
class MuseSparkMoETpuGmmTest(unittest.TestCase):
  """TPU-only test validating `use_gmm_v2=True` with dropless overflow, FSDP pre-gather, and `partial_sum` chunking."""

  def _get_tpu_devices_or_skip(self):
    """Returns >= 4 TPU devices or skips the test on non-TPU hosts."""
    try:
      tpu_devices = jax.devices("tpu")
    except RuntimeError:
      self.skipTest("Requires >= 4 TPU devices for `use_gmm_v2=True` test.")
    if len(tpu_devices) < 4:
      self.skipTest("Requires >= 4 TPU devices for `use_gmm_v2=True` test.")
    return tpu_devices

  def _assert_tpu_gmm_v2_overflow_case(
      self, tpu_devices, *, dim: int, fsdp: int, ep: int, heuristic: bool, seq: int = 640
  ):
    """Compares chunked dropless-overflow `gmm_v2` forward/backward against full-buffer parity on 4 TPUs."""
    kw = {
        "hardware": "tpu",
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "use_gmm_v2_heuristic_tiling": heuristic,
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
        "base_emb_dim": dim,
        "moe_expert_input_dim": dim,
        "base_moe_mlp_dim": dim,
        "num_experts": 2 * ep,
        "num_experts_per_tok": 2,
        "ici_fsdp_parallelism": fsdp,
        "ici_expert_parallelism": ep,
        "max_target_length": seq,
    }
    # At `seq=640`: `ep=2, rbf=0.5` gives 1280 slots vs 512 buffer (2 overflow iterations + 256 tail);
    # `ep=4, rbf=1.5` gives 2560 slots vs 1024 buffer (2 overflow iterations + 512 tail).
    rbf_small = 1.5 if ep == 4 else (0.5 if seq <= 640 else 0.75)
    cfg_small = make_config(ragged_buffer_factor=rbf_small, muse_spark_moe_num_token_chunks=2, **kw)
    cfg_full = make_config(ragged_buffer_factor=-1.0, muse_spark_moe_num_token_chunks=1, **kw)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_small, devices=tpu_devices[:4]), cfg_small.mesh_axes)
    x = jnp.asarray(np.random.RandomState(201 + dim + fsdp).randn(4, seq, dim), dtype=jnp.bfloat16)
    probe = jnp.asarray(np.random.RandomState(202 + dim + fsdp).randn(4, seq, dim), dtype=jnp.bfloat16)
    forced = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, seq, 2))

    @nnx.jit
    def run_and_grad(m, xin, pr=probe, fr=forced):
      def loss_fn(mod, xa):
        out, _ = mod(xa, forced_routed_experts=fr)
        return jnp.mean(out.astype(jnp.float32) * pr.astype(jnp.float32)), out

      return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_small.logical_axis_rules):
      m_small = muse_spark.MuseSparkMoE(cfg_small, mesh, rngs=nnx.Rngs(params=203 + dim))
      m_full = muse_spark.MuseSparkMoE(cfg_full, mesh, rngs=nnx.Rngs(params=204 + dim))
      nnx.update(m_full, nnx.state(m_small))
      if fsdp > 1:
        compiled_small = run_and_grad.lower(m_small, x).compile()
        _assert_no_while_body_collectives(self, compiled_small.as_text())
        (_, y_small), (g_small, dx_small) = compiled_small(m_small, x)
      else:
        (_, y_small), (g_small, dx_small) = run_and_grad(m_small, x)
      (_, y_full), (g_full, dx_full) = run_and_grad(m_full, x)

    np.testing.assert_allclose(np.asarray(y_small, np.float32), np.asarray(y_full, np.float32), atol=2e-2, rtol=2e-2)
    for actual_arr, expect_arr in (
        (dx_small, dx_full),
        (g_small.wi_0.get_value(), g_full.wi_0.get_value()),
        (g_small.wi_1.get_value(), g_full.wi_1.get_value()),
        (g_small.wo.get_value(), g_full.wo.get_value()),
        (g_small.post_expert_norm.scale.get_value(), g_full.post_expert_norm.scale.get_value()),
    ):
      actual_g = np.asarray(actual_arr, np.float32)
      expect_g = np.asarray(expect_arr, np.float32)
      scale_g = max(float(np.max(np.abs(expect_g))), 1e-6)
      self.assertGreater(float(np.linalg.norm(expect_g)), 0.0)
      self.assertLessEqual(float(np.linalg.norm(actual_g - expect_g) / np.linalg.norm(expect_g)), 2e-2)
      np.testing.assert_allclose(actual_g, expect_g, atol=2e-2 * scale_g, rtol=3e-2)

  def test_tpu_gmm_v2_overflow_and_token_chunks_match_full_buffer(self):
    """Fast PR-time TPU `gmm_v2` parity check covering 3D dispatch, `FSDP=2 x EP=2` pre-gather, overflow, and chunking."""
    tpu_devices = self._get_tpu_devices_or_skip()
    self._assert_tpu_gmm_v2_overflow_case(tpu_devices, dim=256, fsdp=2, ep=2, heuristic=False, seq=640)

  # Extended 2D/EP=4/heuristic variants split per case so each stays under 20s; PR-time 3D `FSDP=2 x EP=2` coverage
  # runs in `test_tpu_gmm_v2_overflow_and_token_chunks_match_full_buffer` above.
  @pytest.mark.scheduled_only
  def test_tpu_gmm_v2_overflow_dim128_ep4(self):
    self._assert_tpu_gmm_v2_overflow_case(self._get_tpu_devices_or_skip(), dim=128, fsdp=1, ep=4, heuristic=False)

  @pytest.mark.scheduled_only
  def test_tpu_gmm_v2_overflow_dim128_fsdp2_ep2(self):
    self._assert_tpu_gmm_v2_overflow_case(self._get_tpu_devices_or_skip(), dim=128, fsdp=2, ep=2, heuristic=False)

  @pytest.mark.scheduled_only
  def test_tpu_gmm_v2_overflow_dim256_fsdp2_ep2_heuristic(self):
    self._assert_tpu_gmm_v2_overflow_case(self._get_tpu_devices_or_skip(), dim=256, fsdp=2, ep=2, heuristic=True)

  def test_tpu_gmm_v2_upstream_tokamax_matches_forked(self):
    """Verifies MuseSparkMoE upstream Tokamax GMM/TGMM v2 matches forked kernels on TPU with distinct HLO."""
    from unittest import mock  # pylint: disable=import-outside-toplevel

    try:
      tpu_devices = jax.devices("tpu")
    except RuntimeError:
      self.skipTest("Requires TPU devices for `use_gmm_v2=True` parity test.")
    if (
        muse_spark.megablox_ops.gmm_fuser is None
        or muse_spark.megablox_ops.tokamax_gmm_v2 is None
        or muse_spark.megablox_ops.tokamax_tgmm_v2 is None
        or muse_spark.megablox_ops.op_fusion is None
    ):
      self.skipTest("Requires tokamax >= 0.0.18 for upstream vs forked parity test.")

    seq = 1024
    for dim, fsdp, ep, heuristic, chunks, rbf in (
        (256, 2, 2, False, 2, 0.75),
        (128, 2, 2, False, 2, 0.75),
        (1024, 2, 2, True, 2, 0.75),
        (1024, 1, 1, False, 1, -1.0),
    ):
      if len(tpu_devices) < fsdp * ep:
        continue
      cfg = make_config(
          hardware="tpu",
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_gmm_v2_heuristic_tiling=heuristic,
          dtype="bfloat16",
          weight_dtype="bfloat16",
          base_emb_dim=dim,
          moe_expert_input_dim=dim,
          base_moe_mlp_dim=dim,
          num_experts=8,
          num_experts_per_tok=2,
          ici_fsdp_parallelism=fsdp,
          ici_expert_parallelism=ep,
          ragged_buffer_factor=rbf,
          muse_spark_moe_num_token_chunks=chunks,
          max_target_length=seq,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg, devices=tpu_devices[: fsdp * ep]), cfg.mesh_axes)
      x = jnp.asarray(np.random.RandomState(501 + dim + fsdp + int(heuristic)).randn(4, seq, dim), dtype=jnp.bfloat16)
      probe = jnp.asarray(np.random.RandomState(502 + dim + fsdp).randn(4, seq, dim), dtype=jnp.bfloat16)
      forced = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, seq, 2))

      def _make_runner(use_upstream: bool, pr=probe, fr=forced):
        @nnx.jit
        def run_and_grad(m, xin):
          def loss_fn(mod, xa):
            out, _ = mod(xa, forced_routed_experts=fr)
            return jnp.mean(out.astype(jnp.float32) * pr.astype(jnp.float32)), out

          if use_upstream:
            return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)
          with (
              mock.patch.object(muse_spark.megablox_ops, "gmm_fuser", None),
              mock.patch.object(muse_spark.megablox_ops, "tokamax_gmm_v2", None),
              mock.patch.object(muse_spark.megablox_ops, "tokamax_tgmm_v2", None),
              mock.patch.object(muse_spark.megablox_ops, "op_fusion", None),
          ):
            return nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(m, xin)

        return run_and_grad

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        mod = muse_spark.MuseSparkMoE(cfg, mesh, rngs=nnx.Rngs(params=503 + dim + int(heuristic)))
        mod_fork = muse_spark.MuseSparkMoE(cfg, mesh, rngs=nnx.Rngs(params=504 + dim + int(heuristic)))
        nnx.update(mod_fork, nnx.state(mod))
        comp_up = _make_runner(True).lower(mod, x).compile()
        comp_fork = _make_runner(False).lower(mod_fork, x).compile()
        self.assertNotEqual(comp_up.as_text(), comp_fork.as_text())
        (_, y_up), (g_up, dx_up) = comp_up(mod, x)
        (_, y_fork), (g_fork, dx_fork) = comp_fork(mod_fork, x)

      np.testing.assert_allclose(np.asarray(y_up, np.float32), np.asarray(y_fork, np.float32), atol=1e-2, rtol=1e-2)
      for actual_arr, expect_arr in (
          (dx_up, dx_fork),
          (g_up.wi_0.get_value(), g_fork.wi_0.get_value()),
          (g_up.wi_1.get_value(), g_fork.wi_1.get_value()),
          (g_up.wo.get_value(), g_fork.wo.get_value()),
          (g_up.post_expert_norm.scale.get_value(), g_fork.post_expert_norm.scale.get_value()),
      ):
        actual_g = np.asarray(actual_arr, np.float32)
        expect_g = np.asarray(expect_arr, np.float32)
        scale_g = max(float(np.max(np.abs(expect_g))), 1e-6)
        self.assertGreater(float(np.linalg.norm(expect_g)), 0.0)
        self.assertLessEqual(float(np.linalg.norm(actual_g - expect_g) / np.linalg.norm(expect_g)), 5e-3)
        np.testing.assert_allclose(actual_g, expect_g, atol=2e-2 * scale_g, rtol=2e-2)


if __name__ == "__main__":
  absltest.main()
