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

"""Unit tests for MLA-Aware Hybrid Ulysses Context Parallelism (`mla_hybrid_ulysses`)."""

import re
from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import AttentionType, BATCH_ATTN, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import attention_mla
from maxtext.layers import attention_op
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
    cfg_flash_valid = _make_config(
        mla_hybrid_ulysses=True,
        attention="flash",
        use_tokamax_splash=True,
        use_jax_splash=False,
    )
    self.assertTrue(cfg_flash_valid.mla_hybrid_ulysses)

    invalid_cases = (
        ("non_mla", {"attention_type": AttentionType.GLOBAL.value}),
        ("unsupported_attention", {"attention": "cudnn_flash_te"}),
        ("flash_without_tokamax", {"attention": "flash", "use_tokamax_splash": False}),
        ("flash_with_jax_splash", {"attention": "flash", "use_tokamax_splash": True, "use_jax_splash": True}),
        ("absorbed_mqa", {"use_mla_absorbed_mqa": True, "mla_naive_kvcache": False}),
        ("indexer", {"use_indexer": True}),
        ("ring_strategy", {"context_parallel_strategy": "ring"}),
        ("load_balance", {"context_parallel_load_balance": True}),
        (
            "auto_cp_with_load_balance",
            {"ici_fsdp_parallelism": 2, "ici_context_parallelism": -1, "context_parallel_load_balance": True},
        ),
        ("indivisible_heads", {"base_num_query_heads": 3, "base_num_kv_heads": 3}),
        (
            "indivisible_heads_cp_tp",
            {
                "ici_fsdp_parallelism": 1,
                "ici_context_parallelism": 2,
                "ici_tensor_parallelism": 2,
                "base_num_query_heads": 2,
                "base_num_kv_heads": 2,
            },
        ),
    )
    for name, extra in invalid_cases:
      with self.subTest(case=name), self.assertRaises(ValueError):
        _make_config(mla_hybrid_ulysses=True, **extra)

  def test_hybrid_ulysses_preserves_tensor_head_sharding(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(
        mla_hybrid_ulysses=True,
        ici_fsdp_parallelism=1,
        ici_context_parallelism=2,
        ici_tensor_parallelism=2,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    mod = _build_mla(cfg, mesh)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      head_sharding = mod._hybrid_ulysses_head_sharding(BATCH_ATTN)  # pylint: disable=protected-access
    self.assertEqual(head_sharding.spec[2], ("tensor", "context"))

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

    # Ambient eval rules with unsharded activation_q_length must disable Hybrid Ulysses to match AttentionOp.
    eval_rules = tuple((k, () if k == "activation_q_length" else v) for k, v in cfg_cp2.logical_axis_rules)
    with mesh_cp2, nn_partitioning.axis_rules(eval_rules):
      self.assertFalse(mod_cp2._hybrid_ulysses_active(MODEL_MODE_TRAIN))  # pylint: disable=protected-access

    # Direct `mla_query_projection` call (as used by MLA subclasses overriding `__call__`) must head-shard query.
    with mesh_cp2, nn_partitioning.axis_rules(cfg_cp2.logical_axis_rules):
      x_sh = jax.device_put(
          jnp.zeros((_BATCH, _SEQ_LEN, _HIDDEN), dtype=jnp.float32),
          jax.sharding.NamedSharding(mesh_cp2, jax.sharding.PartitionSpec("fsdp", "context", None)),
      )
      pos_sh = jax.device_put(
          jnp.broadcast_to(jnp.arange(_SEQ_LEN, dtype=jnp.int32)[None, :], (_BATCH, _SEQ_LEN)),
          jax.sharding.NamedSharding(mesh_cp2, jax.sharding.PartitionSpec("fsdp", "context")),
      )
      graphdef, state = nnx.split(mod_cp2)
      q_proj, _ = jax.jit(lambda s, x, p: nnx.merge(graphdef, s).mla_query_projection(x, p, MODEL_MODE_TRAIN))(
          state, x_sh, pos_sh
      )
      self.assertEqual(q_proj.sharding.spec[2], "context")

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
      # Verify Hybrid Ulysses gathers only compact latents (<= B_local * S * kv_lora_rank)
      # and uses all-to-all for Q/O head-sequence resharding rather than full-head K/V all-gather.
      ag_shapes = re.findall(r"=\s*f32\[([0-9,]+)\][^=\n]*\ball-gather\(", hlo_hyb)
      self.assertTrue(ag_shapes, "Expected latent all-gather in compiled Hybrid Ulysses HLO.")
      full_kv_elems = (_BATCH // 2) * _SEQ_LEN * _NUM_HEADS * (_QK_NOPE_DIM + _QK_ROPE_DIM)
      for shape_str in ag_shapes:
        elems = int(np.prod([int(d) for d in shape_str.split(",")]))
        self.assertLess(elems, full_kv_elems, f"Unexpected full-KV all-gather shape [{shape_str}]")
      self.assertIn("all-to-all(", hlo_hyb)

    with self.subTest(shard_mode="explicit"):
      y_hyb, _, _, hlo_hyb = run(_make_config(mla_hybrid_ulysses=True, shard_mode="explicit"), with_grads=False)
      np.testing.assert_allclose(y_hyb, y_ref, rtol=1e-5, atol=1e-5)
      ag_shapes = re.findall(r"=\s*f32\[([0-9,]+)\][^=\n]*\ball-gather\(", hlo_hyb)
      self.assertTrue(ag_shapes, "Expected latent all-gather in explicit Hybrid Ulysses HLO.")
      self.assertIn("all-to-all(", hlo_hyb)

  def test_tpu_flash_attention_hybrid_ulysses_dispatch(self):
    """Verifies `tpu_flash_attention` head-sharded dispatch, replicated segment_ids, and runtime guards."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")

    @jax.tree_util.register_pytree_node_class
    class _FakeSplashKernel:
      """CPU-runnable stand-in for Tokamax Splash MHA verifying local shard shapes."""

      def __init__(self, dummy=None):
        self.dummy = jnp.zeros((1,), jnp.int32) if dummy is None else dummy

      def tree_flatten(self):
        return (self.dummy,), None

      @classmethod
      def tree_unflatten(cls, aux, children):
        del aux
        return cls(children[0])

      def __call__(self, q, k, v, segment_ids=None, sinks=None, **kwargs):
        del sinks, kwargs
        # q/k/v: [H_local, S_full, D]
        scores = jnp.einsum("hsd,htd->hst", q, k)
        s = q.shape[1]
        causal = jnp.tril(jnp.ones((s, s), dtype=jnp.bool_))
        if segment_ids is not None:
          seg_mask = (segment_ids.q[:, None] == segment_ids.kv[None, :]) & (segment_ids.kv[None, :] >= 0)
          mask = causal & seg_mask
        else:
          mask = causal
        scores = jnp.where(mask[None, :, :], scores, -1e30)
        weights = jax.nn.softmax(scores, axis=-1)
        return jnp.einsum("hst,htd->hsd", weights, v)

    recorded_q_seq_shards = []
    recorded_local_shapes = []

    def _fake_make_splash_mha(mask, config, q_seq_shards=1):
      del mask, config
      recorded_q_seq_shards.append(q_seq_shards)
      base_kernel = _FakeSplashKernel()

      @jax.tree_util.register_pytree_node_class
      class _RecordingKernel(_FakeSplashKernel):
        """Records local shard shapes seen inside shard_map."""

        def __call__(self, q, k, v, segment_ids=None, sinks=None, **kwargs):
          recorded_local_shapes.append((q.shape, k.shape, v.shape, None if segment_ids is None else segment_ids.q.shape))
          return super().__call__(q, k, v, segment_ids=segment_ids, sinks=sinks, **kwargs)

      return _RecordingKernel(base_kernel.dummy)

    cfg = _make_config(
        mla_hybrid_ulysses=True,
        attention="flash",
        use_tokamax_splash=True,
        use_jax_splash=False,
        sa_block_q=8,
        sa_block_kv=8,
        sa_block_kv_compute=8,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      op = attention_op.AttentionOp(
          config=cfg,
          mesh=mesh,
          attention_kernel="flash",
          max_target_length=_SEQ_LEN,
          num_query_heads=_NUM_HEADS,
          num_kv_heads=_NUM_HEADS,
          float32_qk_product=True,
          float32_logits=True,
          attention_type=AttentionType.MLA,
          rngs=nnx.Rngs(params=0),
      )

      key_q, key_k, key_v = jax.random.split(jax.random.PRNGKey(21), 3)
      d = _QK_NOPE_DIM + _QK_ROPE_DIM
      q_np = np.asarray(jax.random.normal(key_q, (_BATCH, _SEQ_LEN, _NUM_HEADS, d), jnp.float32))
      k_np = np.asarray(jax.random.normal(key_k, (_BATCH, _SEQ_LEN, _NUM_HEADS, d), jnp.float32))
      v_np = np.asarray(jax.random.normal(key_v, (_BATCH, _SEQ_LEN, _NUM_HEADS, d), jnp.float32))
      seg_np = np.broadcast_to(
          np.concatenate([np.ones(_SEQ_LEN // 2, dtype=np.int32), np.full(_SEQ_LEN // 2, 2, dtype=np.int32)])[None, :],
          (_BATCH, _SEQ_LEN),
      )
      head_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, "context", None))
      seg_sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context"))
      q_in = jax.device_put(q_np, head_sh)
      k_in = jax.device_put(k_np, head_sh)
      v_in = jax.device_put(v_np, head_sh)
      seg_in = jax.device_put(seg_np, seg_sh)

      with mock.patch.object(attention_op.tokamax_splash_kernel, "make_splash_mha", side_effect=_fake_make_splash_mha):
        out, _ = jax.jit(lambda q, k, v, s: op.tpu_flash_attention(q, k, v, s, model_mode=MODEL_MODE_TRAIN))(
            q_in, k_in, v_in, seg_in
        )

    self.assertEqual(recorded_q_seq_shards, [1])
    self.assertEqual(
        recorded_local_shapes[-1],
        ((_NUM_HEADS // 2, _SEQ_LEN, d), (_NUM_HEADS // 2, _SEQ_LEN, d), (_NUM_HEADS // 2, _SEQ_LEN, d), (_SEQ_LEN,)),
    )
    # Compare against pure-NumPy causal + segment-masked reference.
    scores = np.einsum("bshd,bthd->bhst", q_np, k_np)
    causal = np.tril(np.ones((_SEQ_LEN, _SEQ_LEN), dtype=bool))[None, None, :, :]
    seg_mask = (seg_np[:, None, :, None] == seg_np[:, None, None, :]) & (seg_np[:, None, None, :] >= 0)
    scores = np.where(causal & seg_mask, scores, -1e30)
    scores -= np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    ref = np.einsum("bhst,bthd->bshd", weights, v_np)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-5, atol=1e-5)

    # Direct runtime guard: tpu_flash_attention must reject use_tokamax_splash=False.
    cfg_bad = _make_config(mla_hybrid_ulysses=True, attention="dot_product", use_tokamax_splash=False)
    with mesh, nn_partitioning.axis_rules(cfg_bad.logical_axis_rules):
      op_bad = attention_op.AttentionOp(
          config=cfg_bad,
          mesh=mesh,
          attention_kernel="flash",
          max_target_length=_SEQ_LEN,
          num_query_heads=_NUM_HEADS,
          num_kv_heads=_NUM_HEADS,
          attention_type=AttentionType.MLA,
          rngs=nnx.Rngs(params=0),
      )
      with self.assertRaises(ValueError):
        op_bad.tpu_flash_attention(q_in, k_in, v_in, seg_in, model_mode=MODEL_MODE_TRAIN)

    # Defense-in-depth runtime guard: tpu_flash_attention must reject load-balanced CP with Hybrid Ulysses.
    cfg_lb = _make_config(
        mla_hybrid_ulysses=False,
        attention="flash",
        use_tokamax_splash=True,
        use_jax_splash=False,
        context_parallel_load_balance=True,
    )
    with mesh, nn_partitioning.axis_rules(cfg_lb.logical_axis_rules):
      op_lb = attention_op.AttentionOp(
          config=cfg_lb,
          mesh=mesh,
          attention_kernel="flash",
          max_target_length=_SEQ_LEN,
          num_query_heads=_NUM_HEADS,
          num_kv_heads=_NUM_HEADS,
          attention_type=AttentionType.MLA,
          rngs=nnx.Rngs(params=0),
      )
      with mock.patch.object(op_lb, "config", mock.Mock(wraps=cfg_lb, mla_hybrid_ulysses=True)):
        with self.assertRaises(ValueError):
          op_lb.tpu_flash_attention(q_in, k_in, v_in, seg_in, model_mode=MODEL_MODE_TRAIN)

  def test_mla_ulysses_quantize_out_a2a_validation_hlo_and_parity(self):
    """Verifies `mla_ulysses_quantize_out_a2a` config validation, FP8 O/dO/dQ A2A HLO, and parity."""
    # Config validation: requires mla_hybrid_ulysses=True and symmetric positive finite static calibration.
    with self.assertRaises(ValueError):
      _make_config(
          mla_hybrid_ulysses=False,
          mla_ulysses_quantize_out_a2a=True,
          act_quantization_calibration_method="fixed,-16,16",
          bwd_quantization_calibration_method="fixed,-16,16",
      )
    for bad_calib in ("absmax", "fixed,0", "fixed,inf", "fixed,-inf,inf", "fixed,-1,2"):
      with self.subTest(bad_act=bad_calib), self.assertRaises(ValueError):
        _make_config(
            mla_hybrid_ulysses=True,
            mla_ulysses_quantize_out_a2a=True,
            act_quantization_calibration_method=bad_calib,
            bwd_quantization_calibration_method="fixed,-16,16",
        )
      with self.subTest(bad_bwd=bad_calib), self.assertRaises(ValueError):
        _make_config(
            mla_hybrid_ulysses=True,
            mla_ulysses_quantize_out_a2a=True,
            act_quantization_calibration_method="fixed,-16,16",
            bwd_quantization_calibration_method=bad_calib,
        )

    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")

    key_x, key_c = jax.random.split(jax.random.PRNGKey(31))
    x_np = np.asarray(jax.random.normal(key_x, (_BATCH, _SEQ_LEN, _HIDDEN), jnp.float32))
    cot_np = np.asarray(jax.random.normal(key_c, (_BATCH, _SEQ_LEN, _HIDDEN), jnp.float32))
    pos_np = np.broadcast_to(np.arange(_SEQ_LEN, dtype=np.int32)[None, :], (_BATCH, _SEQ_LEN))
    seg_np = np.broadcast_to(
        np.concatenate([np.ones(_SEQ_LEN // 2, dtype=np.int32), np.full(_SEQ_LEN // 2, 2, dtype=np.int32)])[None, :],
        (_BATCH, _SEQ_LEN),
    )

    def run(cfg):
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      mod = _build_mla(cfg, mesh)
      graphdef, params, rest = nnx.split(mod, nnx.Param, ...)

      def loss_fn(p, x_in, pos_in, seg_in):
        m = nnx.merge(graphdef, p, rest)
        y, _ = m(
            x_in,
            x_in,
            inputs_positions=pos_in,
            decoder_segment_ids=seg_in,
            model_mode=MODEL_MODE_TRAIN,
            deterministic=True,
        )
        return jnp.sum(y * jnp.asarray(cot_np)), y

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        x_sh = jax.device_put(x_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None)))
        pos_sh = jax.device_put(pos_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))
        seg_sh = jax.device_put(seg_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context")))
        fn = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
        lowered = fn.lower(params, x_sh, pos_sh, seg_sh)
        lowered_hlo = lowered.as_text("hlo")
        compiled = lowered.compile()
        compiled_hlo = compiled.as_text()
        (_, y), (gp, gx) = compiled(params, x_sh, pos_sh, seg_sh)
      return np.asarray(y), np.asarray(gx), [np.asarray(g) for g in jax.tree.leaves(gp)], lowered_hlo, compiled_hlo

    y_ref, gx_ref, gp_ref, lowered_hlo_ref, compiled_hlo_ref = run(
        _make_config(mla_hybrid_ulysses=True, mla_ulysses_quantize_out_a2a=False)
    )
    y_fp8, gx_fp8, gp_fp8, lowered_hlo_fp8, compiled_hlo_fp8 = run(
        _make_config(
            mla_hybrid_ulysses=True,
            mla_ulysses_quantize_out_a2a=True,
            act_quantization_calibration_method="fixed,-16,16",
            bwd_quantization_calibration_method="fixed,-16,16",
        )
    )

    # Verify lowered HLO pins the sharding boundaries directly on f8e4m3fn (O) and f8e5m2 (dO, dQ).
    self.assertRegex(lowered_hlo_fp8, r"f8e4m3fn\[[^\]]+\](?:\{[^}]+\})?\s+custom-call\([^\n]*Sharding")
    self.assertGreaterEqual(
        len(re.findall(r"f8e5m2\[[^\]]+\](?:\{[^}]+\})?\s+custom-call\([^\n]*Sharding", lowered_hlo_fp8)), 2
    )
    self.assertNotRegex(lowered_hlo_ref, r"f8e(?:4m3fn|5m2)\[[^\]]+\](?:\{[^}]+\})?\s+custom-call\([^\n]*Sharding")

    # Verify compiled HLO executes O, dO, and dQ all-to-all on the quantized type rather than hoisting to f32.
    # On TPU these stay f8e4m3fn/f8e5m2; on CPU XLA's FloatNormalization promotes FP8 collectives to f16 after SPMD.
    narrow_a2a_pat = r"(?:f8e4m3fn|f8e5m2|f16)\[[^\]]+\][^\n]*\ball-to-all\("
    narrow_a2a_fp8 = re.findall(narrow_a2a_pat, compiled_hlo_fp8)
    self.assertGreaterEqual(
        len(narrow_a2a_fp8),
        3,
        f"Expected >=3 narrowed FP8 all-to-all ops (O, dO, dQ) in compiled HLO; got: {narrow_a2a_fp8}",
    )
    self.assertNotRegex(compiled_hlo_ref, narrow_a2a_pat)

    # Numerical parity within FP8 quantization noise.
    def _rel_l2(a, b):
      return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-8))

    self.assertTrue(np.isfinite(y_fp8).all())
    self.assertTrue(np.isfinite(gx_fp8).all())
    self.assertLess(_rel_l2(y_fp8, y_ref), 0.15)
    self.assertLess(_rel_l2(gx_fp8, gx_ref), 0.20)
    for g_fp8, g_ref in zip(gp_fp8, gp_ref):
      self.assertTrue(np.isfinite(g_fp8).all())
      self.assertLess(_rel_l2(g_fp8, g_ref), 0.20)


if __name__ == "__main__":
  absltest.main()
