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

"""Multi-device unit tests for grouped-carry head chunking across MLA Indexer, MLA teacher, and CSA teacher."""

import os
import re
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import AttentionType, HEAD, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.layers import attention_compressed
from maxtext.layers import attention_mla
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding as mt_sharding

try:
  jax.config.update("jax_num_cpu_devices", 4)
except RuntimeError as e:
  if "before backends are initialized" not in str(e):
    raise


_AG_RE = re.compile(r"= (\([^)]+\)|\S+?)(?:\{[^}]*\})? all-gather(?:-start)?\(")
_ELEM_RE = re.compile(r"(f32|bf16|f16|s32|u32|pred)\[([^\]]*)\]")
_DTYPE_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "s32": 4, "u32": 4, "pred": 1}


def _all_gather_stats(hlo: str) -> tuple[int, int]:
  """Returns `(all_gather_count, all_gather_output_bytes)` parsed from XLA HLO text."""
  count, total_bytes = 0, 0
  for match in _AG_RE.finditer(hlo):
    count += 1
    for dtype, dims in _ELEM_RE.findall(match.group(1)):
      elems = 1
      for dim in dims.split(","):
        if dim.strip():
          elems *= int(dim)
      total_bytes += elems * _DTYPE_BYTES.get(dtype, 4)
  return count, total_bytes


def _dedupe_pspec(spec):
  """Drops duplicate mesh axis names across dimensions of a PartitionSpec."""
  seen, out = set(), []
  for entry in spec:
    axes = entry if isinstance(entry, tuple) else ((entry,) if entry is not None else ())
    keep = tuple(ax for ax in axes if ax not in seen)
    seen.update(keep)
    out.append(None if not keep else (keep[0] if len(keep) == 1 else keep))
  return P(*out)


class GroupedCarryHeadChunkingTest(parameterized.TestCase):
  """Verifies trace-time head-shard resolution, HLO collective elimination, and numeric parity."""

  def _require_4_devices(self):
    if len(jax.devices()) < 4:
      if "TEST_SRCDIR" in os.environ:
        self.fail(f"Expected >= 4 JAX devices, got {len(jax.devices())}")
      self.skipTest(f"Requires >= 4 JAX devices, got {len(jax.devices())}")

  def _build_cfg(self, kind, ici, *, num_heads, chunk, out_dir, extra=()):
    """Builds a minimal 4-device MLA or CSA MaxTextConfig."""
    ici_data, ici_fsdp, ici_tensor = ici
    common = [
        None,
        "src/maxtext/configs/base.yml",
        "run_name=head_chunk_test",
        f"base_output_directory={out_dir}",
        "enable_checkpointing=False",
        "attention=dot_product",
        "vocab_size=32",
        "max_target_length=64",
        "max_prefill_predict_length=16",
        "per_device_batch_size=1",
        "dtype=float32",
        "weight_dtype=float32",
        "use_indexer=True",
        "indexer_loss_scaling_factor=0.5",
        f"indexer_n_heads={num_heads}",
        "indexer_head_dim=32",
        "indexer_topk=8",
        f"base_num_query_heads={num_heads}",
        "base_emb_dim=64",
        "q_lora_rank=32",
        f"ici_data_parallelism={ici_data}",
        f"ici_fsdp_parallelism={ici_fsdp}",
        f"ici_tensor_parallelism={ici_tensor}",
    ]
    if kind == "mla":
      extra_args = [
          "decoder_block=deepseek",
          "attention_type=mla",
          f"base_num_kv_heads={num_heads}",
          "head_dim=32",
          "kv_lora_rank=32",
          "qk_nope_head_dim=16",
          "qk_rope_head_dim=16",
          "v_head_dim=32",
          f"mla_qk_head_chunk_size={chunk}",
      ]
    else:
      extra_args = [
          "decoder_block=deepseek4",
          "packing=false",
          "attention_type=compressed",
          "base_num_kv_heads=1",
          "head_dim=32",
          "qk_rope_head_dim=32",
          "o_groups=2",
          "o_lora_rank=16",
          f"csa_qk_head_chunk_size={chunk}",
      ]
    return pyconfig.initialize(common + extra_args + list(extra))

  def _compile_and_run_layer(self, kind, ici, *, num_heads, chunk, extra=()):
    """Compiles and runs fwd+bwd on a real MLA or CompressedAttention module; returns `(loss, dp, dx, hlo)`."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = self._build_cfg(kind, ici, num_heads=num_heads, chunk=chunk, out_dir=tmpdir, extra=extra)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    batch, seq_len, emb_dim = cfg.global_batch_size_to_train_on, 64, cfg.emb_dim
    rules = cfg.logical_axis_rules
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(rules):
      if kind == "mla":
        mod = attention_mla.MLA(
            config=cfg,
            num_query_heads=cfg.num_query_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            inputs_q_shape=(batch, seq_len, emb_dim),
            inputs_kv_shape=(batch, seq_len, emb_dim),
            max_target_length=seq_len,
            max_prefill_predict_length=cfg.max_prefill_predict_length,
            mesh=mesh,
            attention_kernel="dot_product",
            dtype=cfg.dtype,
            dropout_rate=0.0,
            attention_type=cfg.attention_type,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            model_mode=MODEL_MODE_TRAIN,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
      else:
        mod = attention_compressed.CompressedAttention(
            config=cfg,
            num_query_heads=cfg.num_query_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            max_target_length=seq_len,
            mesh=mesh,
            attention_kernel="dot_product",
            inputs_q_shape=(batch, seq_len, emb_dim),
            inputs_kv_shape=(batch, seq_len, emb_dim),
            compress_ratio=4,
            q_lora_rank=cfg.q_lora_rank,
            model_mode=MODEL_MODE_TRAIN,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
      graphdef, params, rest = nnx.split(mod, nnx.Param, ...)
      pspecs = mt_sharding.logical_to_mesh(nnx.get_partition_spec(params), mesh, rules)
      pshard = jax.tree.map(
          lambda sp, arr: NamedSharding(
              mesh, mt_sharding.adjust_pspec_for_indivisible_shapes(_dedupe_pspec(sp), arr.shape, mesh)
          ),
          pspecs,
          params,
          is_leaf=lambda t: isinstance(t, P),
      )
      params = jax.device_put(params, pshard)
      x_sh = mt_sharding.logical_to_mesh_sharding(
          P("activation_batch", "activation_length", "activation_embed"), mesh, rules
      )
      ids_sh = mt_sharding.logical_to_mesh_sharding(P("activation_batch", "activation_length"), mesh, rules)
      x = jax.device_put(jax.random.normal(jax.random.PRNGKey(3), (batch, seq_len, emb_dim), jnp.float32) * 0.05, x_sh)
      pos = jax.device_put(jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch, seq_len)), ids_sh)
      seg = jax.device_put(jnp.ones((batch, seq_len), jnp.int32), ids_sh)

      def loss_fn(p, r, x_):
        m = nnx.merge(graphdef, p, r)
        out = m(x_, x_, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_TRAIN)
        if isinstance(out, tuple):
          out = out[0]
        il = sum(jnp.sum(v) for v in jax.tree.leaves(nnx.state(m, attention_mla.indexer_losses)))
        return jnp.sum(out.astype(jnp.float32) ** 2) * 1e-3 + il

      compiled = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 2))).lower(params, rest, x).compile()
      loss, (dp, dx) = compiled(params, rest, x)
      return float(loss), dp, dx, compiled.as_text()

  @parameterized.named_parameters(
      ("tp1_h16_c4", ((4, 1), ("fsdp", "tensor")), 16, 4, (1, 4, 4)),
      ("tp2_h12_c4_divisible_tp", ((2, 2), ("fsdp", "tensor")), 12, 4, (2, 3, 2)),
      ("tp2_h12_c3_nondivisible_tp", ((2, 2), ("fsdp", "tensor")), 12, 3, (2, 6, 1)),
      ("tp2_h12_c5_nondivisible_tp", ((2, 2), ("fsdp", "tensor")), 12, 5, (2, 3, 2)),
      ("tp4_h16_c4_divisible_tp", ((1, 4), ("data", "tensor")), 16, 4, (4, 4, 1)),
      ("tp4_h16_c8_divisible_tp", ((1, 4), ("data", "tensor")), 16, 8, (4, 2, 2)),
      ("tp4_h16_c2_nondivisible_tp", ((1, 4), ("data", "tensor")), 16, 2, (4, 4, 1)),
      ("tp4_h6_indivisible_fallback", ((1, 4), ("data", "tensor")), 6, 3, (1, 2, 3)),
  )
  def test_resolve_head_chunk_plan(self, mesh_spec, num_heads, chunk, expected):
    """Checks trace-time shard count and chunk dims across TP=1/2/4 and non-divisible chunk sizes."""
    self._require_4_devices()
    mesh_shape, mesh_axes = mesh_spec
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(mesh_shape), mesh_axes)
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = self._build_cfg("mla", (1, 4, 1), num_heads=16, chunk=4, out_dir=tmpdir)
    q = jnp.zeros((2, 8, num_heads, 16), dtype=jnp.float32)
    plan = attention_mla.resolve_head_chunk_plan(q, cfg, mesh, HEAD, chunk)
    self.assertEqual((plan.num_head_shards, plan.num_chunks, plan.local_chunk_size), expected)

  @parameterized.named_parameters(
      ("mla_tp4_c4", "mla", (1, 1, 4), 16, 4, ()),
      ("mla_tp4_c8", "mla", (1, 1, 4), 16, 8, ()),
      ("mla_tp4_c2_nondivisible_tp", "mla", (1, 1, 4), 16, 2, ()),
      ("mla_tp4_mqa_c4", "mla", (1, 1, 4), 16, 4, ("use_mla_absorbed_mqa=True", "mla_naive_kvcache=False")),
      ("mla_tp4_sparse_c4", "mla", (1, 1, 4), 16, 4, ("indexer_sparse_training=True",)),
      ("mla_fsdp2tp2_c4", "mla", (1, 2, 2), 16, 4, ()),
      ("mla_tp2_h12_c4", "mla", (2, 1, 2), 12, 4, ()),
      ("mla_fsdp4_tp1_c4", "mla", (1, 4, 1), 16, 4, ()),
      ("csa_tp4_c4", "csa", (1, 1, 4), 16, 4, ()),
      ("csa_tp4_c8", "csa", (1, 1, 4), 16, 8, ()),
      ("csa_fsdp2tp2_c4", "csa", (1, 2, 2), 16, 4, ()),
      ("csa_tp2_h12_c4", "csa", (2, 1, 2), 12, 4, ()),
  )
  def test_real_layer_grouped_carry_parity_and_no_head_gather(self, kind, ici, num_heads, chunk, extra):
    """Real MLA/CSA layers match native chunk=0 loss/grads and emit zero head-chunk all-gathers."""
    self._require_4_devices()
    ici_tensor = ici[2]
    l0, dp0, dx0, hlo0 = self._compile_and_run_layer(kind, ici, num_heads=num_heads, chunk=0, extra=extra)
    lc, dpc, dxc, hlo = self._compile_and_run_layer(kind, ici, num_heads=num_heads, chunk=chunk, extra=extra)

    np.testing.assert_allclose(lc, l0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(dxc), np.asarray(dx0), rtol=1e-5, atol=1e-6)
    for a, b in zip(jax.tree.leaves(dpc), jax.tree.leaves(dp0)):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)

    if ici_tensor > 1:
      ag0_count, ag0_bytes = _all_gather_stats(hlo0)
      agc_count, agc_bytes = _all_gather_stats(hlo)
      self.assertLessEqual(
          agc_count,
          ag0_count,
          f"Chunked HLO introduced extra all-gather ops ({agc_count} > {ag0_count})",
      )
      self.assertLessEqual(
          agc_bytes,
          ag0_bytes,
          f"Chunked HLO introduced extra all-gather bytes ({agc_bytes} > {ag0_bytes})",
      )

  @parameterized.named_parameters(
      ("tp4_1kv_sparse", (1, 4), 12, 4, True, True),
      ("tp4_multikv_dense", (1, 4), 12, 4, False, False),
      ("fsdp2tp2_1kv_sparse", (2, 2), 12, 3, True, True),
      ("fsdp2tp2_multikv_dense", (2, 2), 12, 3, False, False),
      ("fsdp4_multikv_sparse", (4, 1), 12, 4, False, True),
  )
  def test_explicit_mode_mla_teacher_parity_and_no_gather(self, mesh_shape, num_heads, chunk, is_1kv, sparse_loss):
    """MLA.calculate_indexer_loss supports ShardMode.EXPLICIT with zero all-gathers and parity vs chunk=0."""
    self._require_4_devices()
    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape(mesh_shape),
        ("fsdp", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg0 = self._build_cfg("mla", (1, mesh_shape[0], mesh_shape[1]), num_heads=num_heads, chunk=0, out_dir=tmpdir)
      cfgc = self._build_cfg("mla", (1, mesh_shape[0], mesh_shape[1]), num_heads=num_heads, chunk=chunk, out_dir=tmpdir)
    object.__setattr__(cfg0, "shard_mode", ShardMode.EXPLICIT)
    object.__setattr__(cfgc, "shard_mode", ShardMode.EXPLICIT)

    batch, seq_len, head_dim = 4, 16, 32
    fsdp_ax = "fsdp" if mesh_shape[0] > 1 else None
    tp_ax = "tensor" if mesh_shape[1] > 1 else None
    q_sh = NamedSharding(mesh, P(fsdp_ax, None, tp_ax, None))
    k1_sh = NamedSharding(mesh, P(fsdp_ax, None, None, None))
    mask_sh = NamedSharding(mesh, P(fsdp_ax, None, None))

    rng = np.random.default_rng(7)
    q = jax.device_put(
        jnp.array(rng.normal(scale=0.1, size=(batch, seq_len, num_heads, head_dim)).astype(np.float32)), q_sh
    )
    k_shape = (batch, seq_len, 1 if is_1kv else num_heads, head_dim)
    k = jax.device_put(jnp.array(rng.normal(scale=0.1, size=k_shape).astype(np.float32)), k1_sh if is_1kv else q_sh)
    idx_sc = jax.device_put(jnp.array(rng.normal(scale=0.1, size=(batch, seq_len, seq_len)).astype(np.float32)), mask_sh)
    idx_mk = jax.device_put(jnp.zeros((batch, seq_len, seq_len), dtype=jnp.float32), mask_sh)
    attn_mk = jax.device_put(
        jnp.triu(jnp.full((seq_len, seq_len), -1e9, jnp.float32), k=1)[None, :, :].repeat(batch, axis=0), mask_sh
    )

    with jax.set_mesh(mesh):
      common_kw = {
          "num_query_heads": num_heads,
          "num_kv_heads": num_heads,
          "head_dim": head_dim,
          "inputs_q_shape": (batch, seq_len, 64),
          "inputs_kv_shape": (batch, seq_len, 64),
          "max_target_length": seq_len,
          "max_prefill_predict_length": 8,
          "mesh": mesh,
          "attention_kernel": "dot_product",
          "dtype": jnp.dtype(jnp.float32),
          "dropout_rate": 0.0,
          "attention_type": AttentionType.MLA,
          "q_lora_rank": 32,
          "kv_lora_rank": 32,
          "qk_nope_head_dim": 16,
          "qk_rope_head_dim": 16,
          "v_head_dim": 32,
          "model_mode": MODEL_MODE_TRAIN,
      }
      mla0 = attention_mla.MLA(config=cfg0, rngs=nnx.Rngs(params=0, dropout=1), **common_kw)
      mlac = attention_mla.MLA(config=cfgc, rngs=nnx.Rngs(params=0, dropout=1), **common_kw)
      l0 = jax.jit(lambda q_, k_: mla0.calculate_indexer_loss(idx_sc, q_, k_, attn_mk, idx_mk, sparse_loss, 1.0))(q, k)
      comp = (
          jax.jit(lambda q_, k_: mlac.calculate_indexer_loss(idx_sc, q_, k_, attn_mk, idx_mk, sparse_loss, 1.0))
          .lower(q, k)
          .compile()
      )
      lc = comp(q, k)

    np.testing.assert_allclose(float(lc), float(l0), rtol=1e-5, atol=1e-6)
    hlo_text = comp.as_text()
    assert hlo_text is not None
    ag_count, ag_bytes = _all_gather_stats(hlo_text)
    self.assertEqual(
        ag_count, 0, f"Unexpected all-gathers in Explicit MLA teacher HLO: count={ag_count}, bytes={ag_bytes}"
    )

  def test_explicit_mode_reshape_head_chunks_aligns_replicated_key(self):
    """Reusing query's HeadChunkPlan in EXPLICIT mode aligns a head-replicated key for grouped einsum."""
    self._require_4_devices()
    mesh = Mesh(
        np.array(jax.devices()[:4]).reshape((1, 4)),
        ("fsdp", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = self._build_cfg("mla", (1, 1, 4), num_heads=12, chunk=4, out_dir=tmpdir)
    object.__setattr__(cfg, "shard_mode", ShardMode.EXPLICIT)

    rng = np.random.default_rng(11)
    q_np = rng.normal(scale=0.1, size=(2, 8, 12, 16)).astype(np.float32)
    k_np = rng.normal(scale=0.1, size=(2, 8, 12, 16)).astype(np.float32)
    q = jax.device_put(jnp.array(q_np), NamedSharding(mesh, P(None, None, "tensor", None)))
    k_sharded = jax.device_put(jnp.array(k_np), NamedSharding(mesh, P(None, None, "tensor", None)))
    k_repl = jax.device_put(jnp.array(k_np), NamedSharding(mesh, P(None, None, None, None)))

    with jax.set_mesh(mesh):

      def run_fn(q_, k_):
        plan = attention_mla.resolve_head_chunk_plan(q_, cfg, mesh, HEAD, 4)
        qh = attention_mla.reshape_head_chunks(q_, plan)
        kh = attention_mla.reshape_head_chunks(k_, plan)
        out = jnp.einsum("cghbtd,cghbsd->gbhts", qh, kh)
        return attention_mla.finalize_grouped_head_carry(jnp.sum(out, axis=2), plan)

      ref = jax.jit(run_fn)(q, k_sharded)
      comp = jax.jit(run_fn).lower(q, k_repl).compile()
      got = comp(q, k_repl)

    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-6)
    hlo_text = comp.as_text()
    assert hlo_text is not None
    ag_count, ag_bytes = _all_gather_stats(hlo_text)
    self.assertEqual(
        ag_count, 0, f"Unexpected all-gathers when aligning replicated key: count={ag_count}, bytes={ag_bytes}"
    )

    # Also verify the inverse: head-replicated query (num_head_shards=1) with head-sharded key
    # reshards before jax.lax.reshape without raising a shard-divisibility ValueError.
    q_repl = jax.device_put(jnp.array(q_np), NamedSharding(mesh, P(None, None, None, None)))
    with jax.set_mesh(mesh):
      got_inv = jax.jit(run_fn)(q_repl, k_sharded)
    np.testing.assert_allclose(np.asarray(got_inv), np.asarray(ref), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
  absltest.main()
