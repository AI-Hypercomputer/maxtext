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
"""Unit tests for Tokamax Splash `sa_dq_accum_float32` wiring in AttentionOp."""

from __future__ import annotations

import dataclasses
import os
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import AttentionType
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attention_op
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
import pytest

_BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
_HAS_DQ_ACCUM_FLOAT32 = any(
    f.name == "dq_accum_float32" for f in dataclasses.fields(attention_op.tokamax_splash_kernel.SplashConfig)
)


def _make_config(**overrides):
  """Builds a minimal Tokamax Splash config for `sa_dq_accum_float32` tests."""
  defaults = dict(  # pylint: disable=use-dict-literal
      run_name="test_sa_dq_accum_float32",
      enable_checkpointing=False,
      skip_jax_distributed_system=True,
      hardware="cpu",
      attention="flash",
      use_tokamax_splash=True,
      use_jax_splash=False,
      max_target_length=256,
      sa_block_q=128,
      sa_block_kv=128,
      sa_block_kv_compute=128,
      sa_block_q_dkv=128,
      sa_block_kv_dkv=128,
      sa_block_kv_dkv_compute=128,
      base_num_query_heads=4,
      base_num_kv_heads=4,
      head_dim=128,
  )
  defaults.update(overrides)
  return pyconfig.initialize(["", _BASE_CONFIG], **defaults)


def _mla_overrides():
  return dict(  # pylint: disable=use-dict-literal
      attention_type=AttentionType.MLA.value,
      q_lora_rank=16,
      kv_lora_rank=16,
      qk_nope_head_dim=64,
      qk_rope_head_dim=64,
      v_head_dim=128,
  )


def _make_op(config, attention_type):
  mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
  return attention_op.AttentionOp(
      config=config,
      num_query_heads=config.num_query_heads,
      num_kv_heads=config.num_kv_heads,
      max_target_length=config.max_target_length,
      mesh=mesh,
      attention_kernel="flash",
      attention_type=attention_type,
  )


@pytest.mark.cpu_only
class SplashDqAccumFloat32Test(parameterized.TestCase):
  """Verifies config validation and SplashConfig wiring for `sa_dq_accum_float32`."""

  @parameterized.named_parameters(
      ("default_false_omits_kwarg", False),
      ("enabled_true_passes_kwarg", True),
  )
  def test_create_sa_config_passes_dq_accum_float32_only_when_enabled(self, enabled):
    """Default False omits `dq_accum_float32` for older Tokamax (<=0.0.19); True passes it."""
    config = _make_config(sa_dq_accum_float32=enabled)
    op = _make_op(config, AttentionType.GLOBAL)
    with mock.patch.object(
        attention_op.tokamax_splash_kernel,
        "SplashConfig",
        return_value=mock.sentinel.cfg,
    ) as mock_splash_config:
      sa_config = op._create_sa_config(  # pylint: disable=protected-access
          op._splash_blocks(),  # pylint: disable=protected-access
          q_len=config.max_target_length,
          kv_len=config.max_target_length,
          attn_logits_soft_cap=None,
      )
    self.assertIs(sa_config, mock.sentinel.cfg)
    mock_splash_config.assert_called_once()
    if enabled:
      self.assertIs(mock_splash_config.call_args.kwargs["dq_accum_float32"], True)
    else:
      self.assertNotIn("dq_accum_float32", mock_splash_config.call_args.kwargs)

  @parameterized.named_parameters(
      ("global_false_default", AttentionType.GLOBAL, False, 0),
      ("global_true_dq3", AttentionType.GLOBAL, True, 3),
      ("global_true_unset", AttentionType.GLOBAL, True, 0),
      ("mla_false_default", AttentionType.MLA, False, 0),
      ("mla_true_default_dq3", AttentionType.MLA, True, 0),
      ("mla_true_opt_out_none", AttentionType.MLA, True, -1),
  )
  @unittest.skipUnless(
      _HAS_DQ_ACCUM_FLOAT32,
      "Requires Tokamax with SplashConfig.dq_accum_float32",
  )
  def test_create_sa_config_sets_dq_accum_float32(self, attention_type, enabled, dq_steps):
    overrides = {
        "sa_dq_accum_float32": enabled,
        "dq_reduction_steps": dq_steps,
    }
    if attention_type == AttentionType.MLA:
      overrides.update(_mla_overrides())
    config = _make_config(**overrides)
    op = _make_op(config, attention_type)
    sa_config = op._create_sa_config(  # pylint: disable=protected-access
        op._splash_blocks(),  # pylint: disable=protected-access
        q_len=config.max_target_length,
        kv_len=config.max_target_length,
        attn_logits_soft_cap=None,
    )
    splash_config_cls = attention_op.tokamax_splash_kernel.SplashConfig
    self.assertIsInstance(sa_config, splash_config_cls)
    assert isinstance(sa_config, splash_config_cls)
    self.assertIs(sa_config.dq_accum_float32, enabled)

  @parameterized.named_parameters(
      (
          "requires_tokamax_splash",
          {"sa_dq_accum_float32": True, "use_tokamax_splash": False},
          "sa_dq_accum_float32 requires use_tokamax_splash=True",
      ),
      (
          "requires_flash_attention",
          {"sa_dq_accum_float32": True, "attention": "dot_product"},
          "sa_dq_accum_float32 requires use_tokamax_splash=True and attention='flash'",
      ),
      (
          "rejects_ring_cp",
          {"sa_dq_accum_float32": True, "context_parallel_strategy": "ring"},
          "sa_dq_accum_float32 is not supported with context_parallel_strategy 'ring'",
      ),
  )
  def test_validation_rejects_unsupported_configs(self, overrides, expected_regex):
    with self.assertRaisesRegex(ValueError, expected_regex):
      _make_config(**overrides)

  def test_validation_rejects_usp_cp(self):
    base_cfg = _make_config()
    usp_rules = [
        (k, ("context", "context_usp_ulysses")) if k == "activation_length" else (k, v)
        for k, v in base_cfg.logical_axis_rules
    ]
    mock_devices = [mock.MagicMock(slice_index=0) for _ in range(4)]
    with mock.patch.object(jax, "devices", return_value=mock_devices):
      with self.assertRaisesRegex(
          ValueError,
          "sa_dq_accum_float32 is not supported with context_parallel_strategy 'usp'",
      ):
        _make_config(
            hardware="tpu",
            sa_dq_accum_float32=True,
            context_parallel_strategy="usp",
            ici_context_parallelism=2,
            ici_context_usp_ulysses_parallelism=2,
            logical_axis_rules=usp_rules,
            logical_axis_rules_for_eval=usp_rules,
            max_target_length=512,
        )

  @parameterized.parameters("all_gather", "ulysses")
  def test_validation_accepts_supported_cp_strategies(self, strategy):
    mock_devices = [mock.MagicMock(slice_index=0) for _ in range(4)]
    with mock.patch.object(jax, "devices", return_value=mock_devices):
      config = _make_config(
          hardware="tpu",
          sa_dq_accum_float32=True,
          context_parallel_strategy=strategy,
          context_parallel_load_balance=False,
          ici_context_parallelism=2,
      )
    self.assertTrue(config.sa_dq_accum_float32)


@pytest.mark.tpu_only
@unittest.skipUnless(_HAS_DQ_ACCUM_FLOAT32, "Requires Tokamax with SplashConfig.dq_accum_float32")
class SplashDqAccumFloat32TpuTest(parameterized.TestCase):
  """Verifies live TPU HLO dtype and backward parity for `sa_dq_accum_float32`."""

  @parameterized.named_parameters(
      ("global_dq3_segmented", AttentionType.GLOBAL),
      ("mla_dq3_segmented", AttentionType.MLA),
  )
  def test_tpu_dq_accum_float32_hlo_and_parity(self, attention_type):
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    seq_len = 1024  # kv_steps = 8 exercises multiple revisits to the 3-slot dQ ring buffer.
    shared_kwargs = dict(  # pylint: disable=use-dict-literal
        hardware="tpu",
        dtype="bfloat16",
        dataset_type="synthetic",
        packing=True,
        max_target_length=seq_len,
        per_device_batch_size=1,
        sa_block_q=128,
        sa_block_kv=128,
        sa_block_kv_compute=128,
        sa_block_q_dkv=128,
        sa_block_kv_dkv=128,
        sa_block_kv_dkv_compute=128,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=128,
        dq_reduction_steps=3,
    )
    if attention_type == AttentionType.MLA:
      shared_kwargs.update(_mla_overrides())

    bf16_cfg = _make_config(attention="flash", sa_dq_accum_float32=False, **shared_kwargs)
    f32_cfg = _make_config(attention="flash", sa_dq_accum_float32=True, **shared_kwargs)
    ref_cfg = _make_config(
        **{
            **shared_kwargs,
            "attention": "dot_product",
            "use_tokamax_splash": False,
            "dtype": "float32",
            "matmul_precision": "highest",
        }
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(bf16_cfg), bf16_cfg.mesh_axes)

    def _build_op(cfg, kernel, *, float32_ref: bool = False):
      return attention_op.AttentionOp(
          config=cfg,
          num_query_heads=cfg.num_query_heads,
          num_kv_heads=cfg.num_kv_heads,
          max_target_length=seq_len,
          mesh=mesh,
          attention_kernel=kernel,
          attention_type=attention_type,
          float32_qk_product=float32_ref,
          float32_logits=float32_ref,
      )

    bf16_op = _build_op(bf16_cfg, "flash")
    f32_op = _build_op(f32_cfg, "flash")
    ref_op = _build_op(ref_cfg, "dot_product", float32_ref=True)

    batch = bf16_cfg.global_batch_size_to_load
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    q = jax.random.normal(k1, (batch, seq_len, 4, 128), dtype=jnp.bfloat16) * 0.25
    k = jax.random.normal(k2, (batch, seq_len, 4, 128), dtype=jnp.bfloat16) * 0.25
    v = jax.random.normal(k3, (batch, seq_len, 4, 128), dtype=jnp.bfloat16) * 0.25
    dout = jax.random.normal(k4, (batch, seq_len, 4, 128), dtype=jnp.bfloat16)
    seg_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch, seq_len))

    def _make_step(op_fn):
      def _loss_and_out(q_in, k_in, v_in):
        out = op_fn(q_in, k_in, v_in, seg_ids, positions, MODEL_MODE_TRAIN)
        return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32)), out

      return jax.jit(jax.value_and_grad(_loss_and_out, argnums=(0, 1, 2), has_aux=True))

    bf16_step = _make_step(bf16_op)
    f32_step = _make_step(f32_op)
    ref_step = _make_step(ref_op)

    bf16_lowered = bf16_step.lower(q, k, v)
    f32_lowered = f32_step.lower(q, k, v)
    self.assertIn(f"tensor<3x4x{seq_len}x128xbf16>", bf16_lowered.as_text())
    self.assertIn(f"tensor<3x4x{seq_len}x128xf32>", f32_lowered.as_text())

    (_, out_bf16), (dq_bf16, dk_bf16, dv_bf16) = bf16_lowered.compile()(q, k, v)
    (_, out_f32), (dq_f32, dk_f32, dv_f32) = f32_lowered.compile()(q, k, v)
    (_, _), (dq_ref, _, _) = ref_step(q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))

    self.assertEqual(dq_bf16.dtype, jnp.bfloat16)
    self.assertEqual(dq_f32.dtype, jnp.bfloat16)
    for name, a, b in (
        ("out", out_f32, out_bf16),
        ("dk", dk_f32, dk_bf16),
        ("dv", dv_f32, dv_bf16),
    ):
      np.testing.assert_array_equal(
          np.asarray(a).view(np.uint16),
          np.asarray(b).view(np.uint16),
          err_msg=f"{name} must remain bitwise identical when sa_dq_accum_float32 is enabled",
      )

    dq_ref_f = np.asarray(dq_ref, dtype=np.float32)
    ref_norm = float(np.linalg.norm(dq_ref_f))
    err_bf16 = float(np.linalg.norm(np.asarray(dq_bf16, dtype=np.float32) - dq_ref_f))
    err_f32 = float(np.linalg.norm(np.asarray(dq_f32, dtype=np.float32) - dq_ref_f))
    self.assertLess(err_f32 / ref_norm, 1e-2)
    self.assertLessEqual(err_f32, err_bf16)


if __name__ == "__main__":
  absltest.main()
