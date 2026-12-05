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

"""Unit tests for MLA-Aware Hybrid Ulysses Context Parallelism (`mla_hybrid_ulysses`)."""

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import AttentionType, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attention_mla
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


_BATCH = 2
_SEQ_LEN = 16
_HIDDEN = 128
_NUM_HEADS = 4
_QK_NOPE_DIM = 16
_QK_ROPE_DIM = 8
_V_HEAD_DIM = 16
_Q_LORA_RANK = 32
_KV_LORA_RANK = 24


def _make_config(*, mla_hybrid_ulysses, shard_mode="auto", ici_context_parallelism=2, **overrides):
  """Builds a small MLA config on a 4-device `(fsdp, context)` mesh."""
  kwargs = {
      "run_name": "mla_hybrid_ulysses_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
      "attention_type": AttentionType.MLA.value,
      "attention": "dot_product",
      "shard_mode": shard_mode,
      "ici_fsdp_parallelism": 4 // ici_context_parallelism,
      "ici_context_parallelism": ici_context_parallelism,
      "context_parallel_load_balance": False,
      "per_device_batch_size": 0.5,
      "max_target_length": _SEQ_LEN,
      "base_emb_dim": _HIDDEN,
      "base_num_query_heads": _NUM_HEADS,
      "base_num_kv_heads": _NUM_HEADS,
      "q_lora_rank": _Q_LORA_RANK,
      "kv_lora_rank": _KV_LORA_RANK,
      "qk_nope_head_dim": _QK_NOPE_DIM,
      "qk_rope_head_dim": _QK_ROPE_DIM,
      "v_head_dim": _V_HEAD_DIM,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "mla_hybrid_ulysses": mla_hybrid_ulysses,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _build_mla(cfg, mesh):
  """Instantiates an `attention_mla.MLA` module with deterministic weights."""
  with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
    return attention_mla.MLA(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        attention_kernel=cfg.attention,
        attention_type=AttentionType.MLA,
        inputs_q_shape=(_BATCH, _SEQ_LEN, _HIDDEN),
        inputs_kv_shape=(_BATCH, _SEQ_LEN, _HIDDEN),
        mesh=mesh,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        dropout_rate=0.0,
        name="mla",
        quant=None,
        kv_quant=None,
        q_lora_rank=cfg.q_lora_rank,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_nope_head_dim=cfg.qk_nope_head_dim,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        v_head_dim=cfg.v_head_dim,
        max_position_embeddings=cfg.max_position_embeddings,
        original_max_position_embeddings=cfg.original_max_position_embeddings,
        mscale=cfg.mscale,
        rope_factor=cfg.rope_factor,
        model_mode=MODEL_MODE_TRAIN,
        rngs=nnx.Rngs(params=0),
    )


class MlaHybridUlyssesTest(absltest.TestCase):
  """Tests config validation, activation guards, and forward/backward parity for `mla_hybrid_ulysses`."""

  def test_config_validation(self):
    cfg_default = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
    )
    self.assertFalse(cfg_default.mla_hybrid_ulysses)

    cfg_valid = _make_config(mla_hybrid_ulysses=True)
    self.assertTrue(cfg_valid.mla_hybrid_ulysses)

    invalid_cases = (
        ("non_mla", {"attention_type": AttentionType.GLOBAL.value}),
        ("absorbed_mqa", {"use_mla_absorbed_mqa": True, "mla_naive_kvcache": False}),
        ("indexer", {"use_indexer": True}),
        ("ring_strategy", {"context_parallel_strategy": "ring"}),
        ("load_balance", {"context_parallel_load_balance": True}),
        ("indivisible_heads", {"base_num_query_heads": 3, "base_num_kv_heads": 3}),
    )
    for name, extra in invalid_cases:
      with self.subTest(case=name), self.assertRaises(ValueError):
        _make_config(mla_hybrid_ulysses=True, **extra)

  def test_hybrid_ulysses_inactive_in_prefill_or_cp1(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg_cp2 = _make_config(mla_hybrid_ulysses=True, ici_context_parallelism=2)
    mesh_cp2 = maxtext_utils.get_mesh_from_config(cfg_cp2)
    mod_cp2 = _build_mla(cfg_cp2, mesh_cp2)
    self.assertTrue(mod_cp2._hybrid_ulysses_active(MODEL_MODE_TRAIN))  # pylint: disable=protected-access
    self.assertFalse(mod_cp2._hybrid_ulysses_active(MODEL_MODE_PREFILL))  # pylint: disable=protected-access

    cfg_cp1 = _make_config(mla_hybrid_ulysses=True, ici_context_parallelism=1)
    mesh_cp1 = maxtext_utils.get_mesh_from_config(cfg_cp1)
    mod_cp1 = _build_mla(cfg_cp1, mesh_cp1)
    self.assertFalse(mod_cp1._hybrid_ulysses_active(MODEL_MODE_TRAIN))  # pylint: disable=protected-access

  def test_mla_hybrid_ulysses_forward_and_grad_parity(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    key_x, key_c = jax.random.split(jax.random.PRNGKey(7))
    x_np = np.asarray(jax.random.normal(key_x, (_BATCH, _SEQ_LEN, _HIDDEN), jnp.float32))
    cot_np = np.asarray(jax.random.normal(key_c, (_BATCH, _SEQ_LEN, _HIDDEN), jnp.float32))
    pos_np = np.broadcast_to(np.arange(_SEQ_LEN, dtype=np.int32)[None, :], (_BATCH, _SEQ_LEN))
    # Two packed segments per sequence to verify segment_ids compatibility.
    seg_np = np.broadcast_to(
        np.concatenate([np.ones(_SEQ_LEN // 2, dtype=np.int32), np.full(_SEQ_LEN // 2, 2, dtype=np.int32)])[None, :],
        (_BATCH, _SEQ_LEN),
    )

    def run(cfg, *, with_grads=True):
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      mod = _build_mla(cfg, mesh)
      graphdef, params, rest = nnx.split(mod, nnx.Param, ...)

      def fwd_fn(p, x_in, pos_in, seg_in):
        m = nnx.merge(graphdef, p, rest)
        y, _ = m(
            x_in,
            x_in,
            inputs_positions=pos_in,
            decoder_segment_ids=seg_in,
            model_mode=MODEL_MODE_TRAIN,
            deterministic=True,
        )
        return y

      def loss_fn(p, x_in, pos_in, seg_in):
        y = fwd_fn(p, x_in, pos_in, seg_in)
        return jnp.sum(y * jnp.asarray(cot_np)), y

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        x_sh = jax.device_put(x_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None)))
        pos_sh = jax.device_put(pos_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))
        seg_sh = jax.device_put(seg_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))
        if with_grads:
          fn = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
          compiled = fn.lower(params, x_sh, pos_sh, seg_sh).compile()
          hlo = compiled.as_text()
          (_, y), (gp, gx) = compiled(params, x_sh, pos_sh, seg_sh)
          return np.asarray(y), np.asarray(gx), [np.asarray(g) for g in jax.tree.leaves(gp)], hlo
        fn = jax.jit(fwd_fn)
        compiled = fn.lower(params, x_sh, pos_sh, seg_sh).compile()
        hlo = compiled.as_text()
        y = compiled(params, x_sh, pos_sh, seg_sh)
        return np.asarray(y), None, None, hlo

    # Baseline CP=2 dot_product reference.
    y_ref, gx_ref, gp_ref, _ = run(_make_config(mla_hybrid_ulysses=False, shard_mode="auto"), with_grads=True)

    with self.subTest(shard_mode="auto"):
      y_hyb, gx_hyb, gp_hyb, hlo_hyb = run(_make_config(mla_hybrid_ulysses=True, shard_mode="auto"), with_grads=True)
      np.testing.assert_allclose(y_hyb, y_ref, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(gx_hyb, gx_ref, rtol=1e-5, atol=1e-5)
      self.assertEqual(len(gp_hyb), len(gp_ref))
      for g_hyb, g_ref in zip(gp_hyb, gp_ref):
        np.testing.assert_allclose(g_hyb, g_ref, rtol=1e-5, atol=1e-5)
      # Verify Hybrid Ulysses emits latent all-gather / head-seq resharding over the context axis.
      self.assertIn("all-gather", hlo_hyb)

    with self.subTest(shard_mode="explicit"):
      y_hyb, _, _, hlo_hyb = run(_make_config(mla_hybrid_ulysses=True, shard_mode="explicit"), with_grads=False)
      np.testing.assert_allclose(y_hyb, y_ref, rtol=1e-5, atol=1e-5)
      self.assertIn("all-gather", hlo_hyb)


if __name__ == "__main__":
  absltest.main()
