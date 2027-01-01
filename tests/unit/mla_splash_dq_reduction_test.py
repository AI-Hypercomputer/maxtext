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
"""Unit tests for default Tokamax Splash dq_reduction_steps on MLA attention."""

from __future__ import annotations

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import AttentionType
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.common.common_types import Q_LENGTH
from maxtext.configs import pyconfig
from maxtext.kernels.attention import tokamax_ring_attention
from maxtext.layers import attention_op
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
import pytest

_BASE_CONFIG = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")


def _make_config(**overrides):
  """Builds a minimal Tokamax Splash config for `_create_sa_config` tests."""
  defaults = dict(  # pylint: disable=use-dict-literal
      run_name="test_mla_dq_reduction",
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
      head_dim=64,
  )
  defaults.update(overrides)
  return pyconfig.initialize(["", _BASE_CONFIG], **defaults)


@pytest.mark.cpu_only
class MlaSplashDqReductionTest(parameterized.TestCase):
  """Verifies default and explicit Tokamax Splash `dq_reduction_steps` behavior."""

  @parameterized.named_parameters(
      ("mla_unset_defaults_to_3", AttentionType.MLA, 0, 3),
      ("mla_negative_opt_out_to_none", AttentionType.MLA, -1, None),
      ("compressed_unset_defaults_to_3", AttentionType.COMPRESSED, 0, 3),
      ("global_unset_stays_none", AttentionType.GLOBAL, 0, None),
      ("mla_explicit_3_preserved", AttentionType.MLA, 3, 3),
      ("global_explicit_3_preserved", AttentionType.GLOBAL, 3, 3),
  )
  def test_create_sa_config_dq_reduction_steps(self, attention_type, configured_steps, expected_steps):
    extra_overrides = {
        "attention_type": attention_type.value,
        "dq_reduction_steps": configured_steps,
    }
    if attention_type == AttentionType.MLA:
      extra_overrides.update(
          q_lora_rank=16,
          kv_lora_rank=16,
          qk_nope_head_dim=32,
          qk_rope_head_dim=32,
          v_head_dim=32,
      )
    elif attention_type == AttentionType.COMPRESSED:
      extra_overrides["base_num_kv_heads"] = 1

    config = _make_config(**extra_overrides)
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    op = attention_op.AttentionOp(
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        max_target_length=config.max_target_length,
        mesh=mesh,
        attention_kernel="flash",
        attention_type=attention_type,
    )
    sa_config = op._create_sa_config(  # pylint: disable=protected-access
        op._splash_blocks(),  # pylint: disable=protected-access
        q_len=config.max_target_length,
        kv_len=config.max_target_length,
        attn_logits_soft_cap=None,
    )
    splash_config_cls = attention_op.tokamax_splash_kernel.SplashConfig
    self.assertIsInstance(sa_config, splash_config_cls)
    assert isinstance(sa_config, splash_config_cls)
    self.assertEqual(sa_config.dq_reduction_steps, expected_steps)

  def test_create_sa_config_explicit_1_passthrough(self):
    """Explicit dq_reduction_steps=1 passes through without Tokamax >=0.0.18."""
    config = _make_config(
        attention_type=AttentionType.MLA.value,
        dq_reduction_steps=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    op = attention_op.AttentionOp(
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        max_target_length=config.max_target_length,
        mesh=mesh,
        attention_kernel="flash",
        attention_type=AttentionType.MLA,
    )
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
    self.assertEqual(mock_splash_config.call_args.kwargs["dq_reduction_steps"], 1)

  def test_mla_ring_with_indexer_keeps_unset_dq_reduction_steps_zero(self):
    """MLA ring + sparse indexer still accepts default dq_reduction_steps=0."""
    argv = [
        "",
        _BASE_CONFIG,
        "run_name=test_mla_ring_indexer",
        "enable_checkpointing=False",
        "skip_jax_distributed_system=True",
        "hardware=tpu",
        "attention=flash",
        "attention_type=mla",
        "use_tokamax_splash=True",
        "use_jax_splash=False",
        "use_indexer=True",
        "q_lora_rank=16",
        "context_parallel_strategy=ring",
        "context_parallel_load_balance=False",
        "ici_context_parallelism=2",
        "packing=False",
        "dataset_type=synthetic",
        "max_target_length=2048",
    ]
    mock_devices = [mock.MagicMock(slice_index=0) for _ in range(8)]
    with mock.patch.object(jax, "devices", return_value=mock_devices):
      config = pyconfig.initialize(argv)

    self.assertEqual(config.dq_reduction_steps, 0)
    ring_sa_config = tokamax_ring_attention.build_splash_config(
        config,
        q_seq_len=config.max_target_length,
        kv_seq_len=config.max_target_length,
        context_parallel_size=2,
    )
    self.assertIsNone(ring_sa_config.dq_reduction_steps)

  @parameterized.named_parameters(
      ("causal", False),
      ("load_balanced_causal", True),
  )
  def test_all_gather_cp_manual_sharding_spec_shards_dkv_dynamic_grid(self, load_balanced):
    """all_gather CP with default dq_reduction_steps=3 shards dynamic-grid dkv_mask_info."""
    cp_size = 2
    if len(jax.devices()) < cp_size:
      self.skipTest("Requires at least 2 devices for a context mesh.")
    seq_len = 512
    config = _make_config(
        attention_type=AttentionType.MLA.value,
        dq_reduction_steps=0,
        context_parallel_strategy="all_gather",
        ici_context_parallelism=cp_size,
        context_parallel_load_balance=load_balanced,
        max_target_length=seq_len,
        per_device_batch_size=1.0,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=32,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    shard_map_kwargs = {}
    captured_args = []

    def fake_shard_map(f, **kwargs):
      del f
      shard_map_kwargs.update(kwargs)

      def _run(query, *args):
        captured_args.extend((query, *args))
        return jnp.zeros_like(query), None

      return _run

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      op = attention_op.AttentionOp(
          config=config,
          num_query_heads=config.num_query_heads,
          num_kv_heads=config.num_kv_heads,
          max_target_length=seq_len,
          mesh=mesh,
          attention_kernel="flash",
          attention_type=AttentionType.MLA,
      )
      q_seq_spec = op._logical_to_mesh_axes((Q_LENGTH,))  # pylint: disable=protected-access
      batch = config.global_batch_size_to_train_on
      query = jnp.zeros((batch, seq_len, config.num_query_heads, 64), jnp.bfloat16)
      value = jnp.zeros((batch, seq_len, config.num_kv_heads, 32), jnp.bfloat16)
      with mock.patch.object(jax, "shard_map", side_effect=fake_shard_map):
        op.tpu_flash_attention(query, query, value, None, model_mode=MODEL_MODE_TRAIN)

    self.assertEqual(q_seq_spec, jax.sharding.PartitionSpec("context"))
    splash_config_cls = attention_op.tokamax_splash_kernel.SplashConfig
    sa_configs = [a for a in captured_args if isinstance(a, splash_config_cls)]
    self.assertLen(sa_configs, 1)
    self.assertEqual(sa_configs[0].dq_reduction_steps, 3)

    kernel_cls = attention_op.tokamax_splash_kernel.SplashAttentionKernel
    kernels = [a for a in captured_args if isinstance(a, kernel_cls)]
    kernel_specs = [spec for spec in shard_map_kwargs["in_specs"] if isinstance(spec, kernel_cls)]
    self.assertLen(kernels, 1)
    self.assertLen(kernel_specs, 1)

    kernel = kernels[0]
    kernel_spec = kernel_specs[0]
    assert kernel.dkv_mask_info is not None
    assert kernel_spec.dkv_mask_info is not None
    dynamic_fields = (
        "active_rows",
        "active_cols",
        "num_active_blocks",
        "block_mask",
        "q_sequence",
    )
    for field in dynamic_fields:
      self.assertIsNotNone(getattr(kernel.fwd_mask_info, field))
      self.assertIsNotNone(getattr(kernel.dkv_mask_info, field))
      self.assertEqual(getattr(kernel_spec.fwd_mask_info, field), q_seq_spec)
      self.assertEqual(getattr(kernel_spec.dkv_mask_info, field), q_seq_spec)
    assert kernel.dkv_mask_info.num_active_blocks is not None
    self.assertEqual(kernel.dkv_mask_info.num_active_blocks.shape, (cp_size,))


@pytest.mark.tpu_only
class MlaSplashDqReductionTpuTest(parameterized.TestCase):
  """Verifies Tokamax Splash MLA backward with default dq_reduction_steps=3."""

  @parameterized.named_parameters(
      ("segment_ids_128", False, 64, 64, 128),
      ("static_grid_ignore_segment_ids_asymmetric_192_128", True, 128, 64, 128),
  )
  def test_mla_tokamax_splash_backward_ring_buffer_parity(
      self,
      sa_ignore_segment_ids,
      qk_nope_head_dim,
      qk_rope_head_dim,
      v_head_dim,
  ):
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend.")
    seq_len = 640  # kv_steps = 5 > 4 exercises the 3-slot bf16 dQ ring buffer.
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    shared_kwargs = dict(  # pylint: disable=use-dict-literal
        hardware="tpu",
        attention_type=AttentionType.MLA.value,
        dtype="bfloat16",
        dataset_type="synthetic",
        packing=False,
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
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        dq_reduction_steps=0,
    )
    flash_cfg = _make_config(
        attention="flash",
        sa_ignore_segment_ids=sa_ignore_segment_ids,
        **shared_kwargs,
    )
    ref_cfg = _make_config(attention="dot_product", use_tokamax_splash=False, **shared_kwargs)
    mesh = Mesh(maxtext_utils.create_device_mesh(flash_cfg), flash_cfg.mesh_axes)
    flash_op = attention_op.AttentionOp(
        config=flash_cfg,
        num_query_heads=flash_cfg.num_query_heads,
        num_kv_heads=flash_cfg.num_kv_heads,
        max_target_length=seq_len,
        mesh=mesh,
        attention_kernel="flash",
        attention_type=AttentionType.MLA,
    )
    sa_config = flash_op._create_sa_config(  # pylint: disable=protected-access
        flash_op._splash_blocks(),  # pylint: disable=protected-access
        q_len=seq_len,
        kv_len=seq_len,
        attn_logits_soft_cap=None,
    )
    splash_config_cls = attention_op.tokamax_splash_kernel.SplashConfig
    self.assertIsInstance(sa_config, splash_config_cls)
    assert isinstance(sa_config, splash_config_cls)
    self.assertEqual(sa_config.dq_reduction_steps, 3)

    ref_op = attention_op.AttentionOp(
        config=ref_cfg,
        num_query_heads=ref_cfg.num_query_heads,
        num_kv_heads=ref_cfg.num_kv_heads,
        max_target_length=seq_len,
        mesh=mesh,
        attention_kernel="dot_product",
        attention_type=AttentionType.MLA,
    )
    batch = flash_cfg.global_batch_size_to_load
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    q = jax.random.normal(k1, (batch, seq_len, 4, qk_head_dim), dtype=jnp.bfloat16) * 0.25
    k = jax.random.normal(k2, (batch, seq_len, 4, qk_head_dim), dtype=jnp.bfloat16) * 0.25
    v = jax.random.normal(k3, (batch, seq_len, 4, v_head_dim), dtype=jnp.bfloat16) * 0.25
    dout = jax.random.normal(k4, (batch, seq_len, 4, v_head_dim), dtype=jnp.bfloat16)
    seg_ids = jnp.ones((batch, seq_len), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch, seq_len))

    def _loss_and_out(op_fn, q_in, k_in, v_in):
      out = op_fn(q_in, k_in, v_in, seg_ids, positions, MODEL_MODE_TRAIN)
      return jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32)), out

    (_, flash_out), flash_grads = jax.jit(
        jax.value_and_grad(lambda *a: _loss_and_out(flash_op, *a), argnums=(0, 1, 2), has_aux=True)
    )(q, k, v)
    (_, ref_out), ref_grads = jax.jit(
        jax.value_and_grad(lambda *a: _loss_and_out(ref_op, *a), argnums=(0, 1, 2), has_aux=True)
    )(q, k, v)

    np.testing.assert_allclose(
        np.asarray(flash_out, dtype=np.float32),
        np.asarray(ref_out, dtype=np.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    for name, g_flash, g_ref in zip(("dq", "dk", "dv"), flash_grads, ref_grads, strict=True):
      np.testing.assert_allclose(
          np.asarray(g_flash, dtype=np.float32),
          np.asarray(g_ref, dtype=np.float32),
          atol=6e-2,
          rtol=6e-2,
          err_msg=f"Gradient mismatch for {name}",
      )


if __name__ == "__main__":
  absltest.main()
