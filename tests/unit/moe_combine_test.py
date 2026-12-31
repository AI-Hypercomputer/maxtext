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

"""Reference tests for the MoE top-k combine (un-sort + weighted sum) paths.

Covers `RoutedMoE.unpermute` (generic gather branch) and `sort_activations.unroute` /
`sort_activations.route` (non-Mosaic path), forward and backward, against a NumPy reference.
These paths index in (k, tokens) order so the combine sums over a major axis instead of
reshaping the [tokens * k, emb] activations to [tokens, k, emb].
"""

import collections
import types
import unittest

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common import common_types as ctypes
from maxtext.configs import pyconfig
from maxtext.kernels import sort_activations
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


def _routing(rng, num_tokens, k, num_experts):
  """Random top-k expert ids: k distinct experts per token."""
  return np.stack([rng.permutation(num_experts)[:k] for _ in range(num_tokens)]).astype(np.int32)


def _fake_moe(
    k,
    float32_weight_sum=False,
    decoder_block=ctypes.DecoderBlockType.DEEPSEEK,
    prefetch_fsdp_weights=False,
    ep_size=1,
    hardware="tpu",
    mesh=None,
):
  """The attributes `RoutedMoE.unpermute` reads on its generic (no ragged sort / TC routing) branch."""
  config = types.SimpleNamespace(
      use_ragged_sort=False,
      use_ring_of_experts=False,
      prefetch_fsdp_weights=prefetch_fsdp_weights,
      moe_use_direct_token_gather=False,
      matmul_precision="highest",
      decoder_block=decoder_block,
      float32_weight_sum=float32_weight_sum,
      hardware=hardware,
  )
  return types.SimpleNamespace(
      config=config,
      mesh=mesh,
      num_experts_per_tok=k,
      dtype=jnp.float32,
      get_expert_parallelism_size=lambda: ep_size,
  )


class UnpermuteReferenceTest(unittest.TestCase):
  """`RoutedMoE.unpermute` matches out[t] = sum_k w[t, k] * expert_out[sorted position of (t, k)]."""

  def _check(
      self,
      batch,
      seq,
      k,
      num_experts,
      emb,
      use_custom_sort_vjp,
      float32_weight_sum=False,
      prefetch_fsdp_weights=False,
      ep_size=1,
  ):
    """Checks forward and backward parity of `RoutedMoE.unpermute` against a NumPy reference."""
    rng = np.random.default_rng(0)
    num_tokens = batch * seq
    selected = _routing(rng, num_tokens, k, num_experts)
    # As in RoutedMoE.permute: sort the flattened (token, k) slots by expert.
    sort_idx = np.argsort(selected.reshape(-1), kind="stable").astype(np.int32)
    intermediate = rng.standard_normal((num_tokens * k, emb)).astype(np.float32)
    weights = rng.standard_normal((batch, seq, k)).astype(np.float32)
    fake = _fake_moe(
        k,
        float32_weight_sum=float32_weight_sum,
        prefetch_fsdp_weights=prefetch_fsdp_weights,
        ep_size=ep_size,
    )

    def f(inter, w):
      return moe.RoutedMoE.unpermute(
          fake, inter, jnp.asarray(sort_idx), w, batch, seq, use_custom_sort_vjp=use_custom_sort_vjp
      )

    # Reference: slot s = t * k + j sits at row inv[s] of `intermediate`.
    inv = np.argsort(sort_idx)
    w2 = weights.reshape(num_tokens, k)
    want = np.einsum("tke,tk->te", intermediate[inv].reshape(num_tokens, k, emb), w2).reshape(batch, seq, emb)
    got = f(jnp.asarray(intermediate), jnp.asarray(weights))
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-5)

    # Backward vs. autodiff of a plain-jnp reference.
    cot = rng.standard_normal((batch, seq, emb)).astype(np.float32)

    def ref(inter, w):
      gathered = inter[jnp.asarray(inv)].reshape(num_tokens, k, emb)
      return jnp.einsum("tke,tk->te", gathered, w.reshape(num_tokens, k)).reshape(batch, seq, emb)

    got_g = jax.vjp(f, jnp.asarray(intermediate), jnp.asarray(weights))[1](jnp.asarray(cot))
    want_g = jax.vjp(ref, jnp.asarray(intermediate), jnp.asarray(weights))[1](jnp.asarray(cot))
    for g, w in zip(got_g, want_g):
      np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-5, atol=1e-5)

  def test_custom_sort_vjp(self):
    for k in (4, 8):
      for prefetch, ep_size in ((False, 1), (True, 1), (False, 4)):
        with self.subTest(k=k, prefetch_fsdp_weights=prefetch, ep_size=ep_size):
          self._check(
              batch=2,
              seq=8,
              k=k,
              num_experts=16,
              emb=8,
              use_custom_sort_vjp=True,
              prefetch_fsdp_weights=prefetch,
              ep_size=ep_size,
          )

  def test_default_vjp(self):
    for k in (4, 8):
      for prefetch, ep_size in ((False, 1), (True, 1), (False, 4)):
        with self.subTest(k=k, prefetch_fsdp_weights=prefetch, ep_size=ep_size):
          self._check(
              batch=2,
              seq=8,
              k=k,
              num_experts=16,
              emb=8,
              use_custom_sort_vjp=False,
              prefetch_fsdp_weights=prefetch,
              ep_size=ep_size,
          )

  def test_unpermute_combine_layout_by_k(self):
    """EP=1 without prefetch uses (K, B, E) if k % 8 != 0, else (B, K, E)."""
    rng = np.random.default_rng(7)
    cases = (
        (4, "tensor<4x16x32xbf16>"),
        (8, "tensor<16x8x32xbf16>"),
    )
    for k, want_lhs_type in cases:
      with self.subTest(k=k):
        selected = _routing(rng, 16, k, 16)
        order = np.argsort(selected.reshape(-1), kind="stable")
        sort_idx = jnp.asarray(order.astype(np.int32))
        inter = jnp.zeros((16 * k, 32), dtype=jnp.bfloat16)
        w = jnp.ones((2, 8, k), dtype=jnp.bfloat16)
        fake = _fake_moe(
            k,
            float32_weight_sum=False,
            prefetch_fsdp_weights=False,
            ep_size=1,
        )
        fake.dtype = jnp.bfloat16

        def unpermute_fn(i, wt, fk=fake, si=sort_idx):
          return moe.RoutedMoE.unpermute(fk, i, si, wt, 2, 8)

        stablehlo = jax.jit(unpermute_fn).lower(inter, w).as_text()
        self.assertIn(want_lhs_type, stablehlo)

  def test_k1_and_k8(self):
    for k in (1, 8):
      with self.subTest(k=k):
        self._check(batch=1, seq=6, k=k, num_experts=16, emb=4, use_custom_sort_vjp=True)

  def test_float32_weight_sum(self):
    self._check(batch=2, seq=4, k=2, num_experts=8, emb=8, use_custom_sort_vjp=True, float32_weight_sum=True)

  def test_transposed_combine_avoids_dot_general_and_matches_reference(self):
    """Narrow transposed (K in 2..4) combine avoids dot_general and matches einsum; K=1 and K=8 keep dot_general."""
    rng = np.random.default_rng(11)
    batch, seq, emb, num_experts = 2, 16, 64, 16
    num_tokens = batch * seq
    for k, ep_size, float32_weight_sum in ((2, 1, True), (2, 2, True), (3, 1, True), (4, 1, False)):
      with self.subTest(k=k, ep_size=ep_size, float32_weight_sum=float32_weight_sum):
        selected = _routing(rng, num_tokens, k, num_experts)
        sort_idx = jnp.asarray(np.argsort(selected.reshape(-1), kind="stable").astype(np.int32))
        inter_np = rng.standard_normal((num_tokens * k, emb)).astype(np.float32)
        weights_np = rng.standard_normal((batch, seq, k)).astype(np.float32)
        inter = jnp.asarray(inter_np, dtype=jnp.bfloat16)
        weights = jnp.asarray(weights_np, dtype=jnp.bfloat16)
        fake = _fake_moe(
            k,
            float32_weight_sum=float32_weight_sum,
            prefetch_fsdp_weights=False,
            ep_size=ep_size,
        )
        fake.dtype = jnp.bfloat16

        def unpermute_fn(i, wt, fk=fake, si=sort_idx):
          return moe.RoutedMoE.unpermute(fk, i, si, wt, batch, seq)

        stablehlo = jax.jit(unpermute_fn).lower(inter, weights).as_text()
        self.assertNotIn("stablehlo.dot_general", stablehlo)
        want_mul_dtype = "f32" if float32_weight_sum else "bf16"
        self.assertRegex(stablehlo, rf"stablehlo\.multiply .* : tensor<{k}x{num_tokens}x{emb}x{want_mul_dtype}>")

        inv = jnp.asarray(np.argsort(np.asarray(sort_idx)))

        def mul_sum_ref_fn(i, wt, idx=inv, top_k=k, f32_ws=float32_weight_sum):
          gathered = i[idx].reshape(num_tokens, top_k, emb)
          w_2d = wt.reshape(num_tokens, top_k)
          if f32_ws:
            gathered = gathered.astype(jnp.float32)
            w_2d = w_2d.astype(jnp.float32)
          return jnp.sum(gathered * w_2d[:, :, None], axis=1).reshape(batch, seq, emb).astype(jnp.bfloat16)

        def einsum_ref_fn(i, wt, idx=inv, top_k=k, f32_ws=float32_weight_sum):
          gathered = jnp.transpose(i[idx].reshape(num_tokens, top_k, emb), (1, 0, 2))
          w_t = wt.reshape(num_tokens, top_k).T
          if f32_ws:
            gathered = gathered.astype(jnp.float32)
            w_t = w_t.astype(jnp.float32)
          out = jnp.einsum("KBE,KB -> BE", gathered, w_t, precision=jax.lax.Precision.HIGHEST)
          return out.reshape(batch, seq, emb).astype(jnp.bfloat16)

        got, vjp_got = jax.vjp(unpermute_fn, inter, weights)
        want_ms, vjp_ms = jax.vjp(mul_sum_ref_fn, inter, weights)
        want_es, vjp_es = jax.vjp(einsum_ref_fn, inter, weights)
        es_fwd_tol = 1e-2 if float32_weight_sum else 3e-2
        # When float32_weight_sum=False, d_weights sums `emb` (64) bf16-rounded products vs CPU f32 dot_general.
        es_bwd_atol = 1e-2 if float32_weight_sum else 2.5e-1
        np.testing.assert_allclose(
            np.asarray(got, dtype=np.float32), np.asarray(want_ms, dtype=np.float32), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            np.asarray(got, dtype=np.float32), np.asarray(want_es, dtype=np.float32), rtol=es_fwd_tol, atol=es_fwd_tol
        )
        cot = jnp.asarray(rng.standard_normal((batch, seq, emb)).astype(np.float32), dtype=jnp.bfloat16)
        for g, w_grad in zip(vjp_got(cot), vjp_ms(cot)):
          np.testing.assert_allclose(
              np.asarray(g, dtype=np.float32), np.asarray(w_grad, dtype=np.float32), rtol=1e-2, atol=1e-2
          )
        for g, e_grad in zip(vjp_got(cot), vjp_es(cot)):
          np.testing.assert_allclose(
              np.asarray(g, dtype=np.float32), np.asarray(e_grad, dtype=np.float32), rtol=5e-2, atol=es_bwd_atol
          )

    for k, ep_size in ((1, 1), (8, 2)):
      with self.subTest(preserved_dot_general_k=k, ep_size=ep_size):
        selected = _routing(rng, num_tokens, k, num_experts)
        sort_idx = jnp.asarray(np.argsort(selected.reshape(-1), kind="stable").astype(np.int32))
        inter = jnp.ones((num_tokens * k, emb), dtype=jnp.bfloat16)
        weights = jnp.ones((batch, seq, k), dtype=jnp.bfloat16)
        fake = _fake_moe(k, float32_weight_sum=True, prefetch_fsdp_weights=False, ep_size=ep_size)
        fake.dtype = jnp.bfloat16

        def unpermute_preserved_fn(i, wt, fk=fake, si=sort_idx):
          return moe.RoutedMoE.unpermute(fk, i, si, wt, batch, seq)

        stablehlo = jax.jit(unpermute_preserved_fn).lower(inter, weights).as_text()
        self.assertIn("stablehlo.dot_general", stablehlo)

    host_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    host_is_non_tpu = jax.devices()[0].platform != "tpu"
    fake_abstract_dev = collections.namedtuple("_FakeAbstractDevice", ("platform",))
    abstract_tpu_mesh = jax.sharding.AbstractMesh((1,), ("data",), abstract_device=fake_abstract_dev("tpu"))
    abstract_cpu_mesh = jax.sharding.AbstractMesh((1,), ("data",), abstract_device=fake_abstract_dev("cpu"))
    platform_cases = (
        ("config_cpu", 2, {"hardware": "cpu"}, True),
        ("concrete_host_mesh", 4, {"hardware": "tpu", "mesh": host_mesh}, host_is_non_tpu),
        ("abstract_tpu_mesh", 3, {"hardware": "cpu", "mesh": abstract_tpu_mesh}, False),
        ("abstract_cpu_mesh", 3, {"hardware": "tpu", "mesh": abstract_cpu_mesh}, True),
    )
    for label, k, kwargs, expect_dot_general in platform_cases:
      with self.subTest(platform_case=label, k=k):
        selected = _routing(rng, num_tokens, k, num_experts)
        sort_idx = jnp.asarray(np.argsort(selected.reshape(-1), kind="stable").astype(np.int32))
        inter = jnp.ones((num_tokens * k, emb), dtype=jnp.bfloat16)
        weights = jnp.ones((batch, seq, k), dtype=jnp.bfloat16)
        fake = _fake_moe(k, float32_weight_sum=False, prefetch_fsdp_weights=False, ep_size=1, **kwargs)
        fake.dtype = jnp.bfloat16

        def unpermute_platform_fn(i, wt, fk=fake, si=sort_idx):
          return moe.RoutedMoE.unpermute(fk, i, si, wt, batch, seq)

        stablehlo = jax.jit(unpermute_platform_fn).lower(inter, weights).as_text()
        if expect_dot_general:
          self.assertIn("stablehlo.dot_general", stablehlo)
        else:
          self.assertNotIn("stablehlo.dot_general", stablehlo)


class UnrouteReferenceTest(unittest.TestCase):
  """`sort_activations.unroute` / `route` (non-Mosaic path) match a NumPy reference, forward and backward."""

  def test_unroute_and_route_backward(self):
    rng = np.random.default_rng(1)
    for num_tokens, k, num_experts, emb in ((5, 1, 4, 3), (16, 4, 32, 8), (7, 8, 16, 5)):
      with self.subTest(num_tokens=num_tokens, k=k):
        selected = _routing(rng, num_tokens, k, num_experts)
        order = np.argsort(selected.reshape(-1), kind="stable")  # sorted row r holds slot order[r]
        routed = rng.standard_normal((num_tokens * k, emb)).astype(np.float32)
        inv = np.argsort(order)
        want = routed[inv].reshape(num_tokens, k, emb).sum(axis=1)

        got = sort_activations.unroute(jnp.asarray(routed), jnp.asarray(selected), False)
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-5)

        # route's backward is _unroute_impl: d tokens[t] = sum over the k sorted rows holding t.
        tokens = rng.standard_normal((num_tokens, emb)).astype(np.float32)
        cot = rng.standard_normal((num_tokens * k, emb)).astype(np.float32)
        _, vjp = jax.vjp(lambda x, s=jnp.asarray(selected): sort_activations.route(x, s, False), jnp.asarray(tokens))
        (d_tokens,) = vjp(jnp.asarray(cot))
        np.testing.assert_allclose(
            np.asarray(d_tokens), cot[inv].reshape(num_tokens, k, emb).sum(axis=1), rtol=1e-5, atol=1e-5
        )


class DenseMatmulCombineDtypeTest(unittest.TestCase):
  """RoutedMoE.dense_matmul with capacity_factor > 0 keeps self.dtype."""

  def test_capacity_factor_combine_preserves_bfloat16_dtype(self):
    def _build_layer(capacity_factor):
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="dense_matmul_combine_dtype",
          enable_checkpointing=False,
          decoder_block="deepseek",
          dtype="bfloat16",
          weight_dtype="float32",
          sparse_matmul=False,
          megablox=False,
          float32_gate_logits=True,
          float32_weight_sum=True,
          capacity_factor=capacity_factor,
          num_experts=4,
          num_experts_per_tok=2,
          base_emb_dim=16,
          base_mlp_dim=32,
          base_moe_mlp_dim=32,
          per_device_batch_size=1,
          max_target_length=4,
      )
      devices = maxtext_utils.create_device_mesh(cfg)
      mesh = jax.sharding.Mesh(devices, cfg.mesh_axes)
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
      return cfg, mesh, layer

    def _scan_step(carry, _):
      return layer_cap(carry)[0], None

    cfg, mesh, layer_cap = _build_layer(capacity_factor=8.0)
    _, _, layer_dropless = _build_layer(capacity_factor=-1.0)
    shape = (jax.device_count(), 4, 16)
    inputs = jax.random.normal(jax.random.PRNGKey(1), shape, dtype=jnp.bfloat16)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out_cap, _, _ = layer_cap(inputs)
      out_dropless, _, _ = layer_dropless(inputs)
      scanned, _ = jax.lax.scan(_scan_step, inputs, None, length=2)
    self.assertEqual(out_cap.dtype, jnp.bfloat16)
    self.assertEqual(scanned.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        out_cap.astype(jnp.float32),
        out_dropless.astype(jnp.float32),
        rtol=2e-2,
        atol=1e-2,
    )


class RouterPairwiseTopkTest(unittest.TestCase):
  """Verifies `moe_router_pairwise_topk` bitwise parity (fwd + bwd) and config validation."""

  def test_topk_rank_bitwise_parity_with_ties_and_neginf(self):
    key = jax.random.PRNGKey(21)
    rand_x = jax.random.normal(key, (4, 16, 32), dtype=jnp.float32)
    ties_x = jnp.broadcast_to(jnp.array([1.0, 2.0, 2.0, -jnp.inf, 2.0, 0.5, -jnp.inf, 1.0]), (2, 4, 8))
    all_eq = jnp.full((2, 4, 16), -jnp.inf, dtype=jnp.float32)
    for x, k in ((rand_x, 8), (ties_x, 4), (all_eq, 4)):
      ref_v, ref_i = jax.lax.top_k(x, k=k)
      got_v, got_i = moe._topk_rank(x, k=k, vals=True)
      np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))
      np.testing.assert_array_equal(np.asarray(got_v), np.asarray(ref_v))
      ref_m = jnp.sum(jax.nn.one_hot(ref_i, x.shape[-1], dtype=jnp.float32), axis=-2)
      got_m = moe._topk_rank(x, k=k, mask=True)
      np.testing.assert_array_equal(np.asarray(got_m), np.asarray(ref_m))

    # Backward parity for vals=True.
    cot = jax.random.normal(jax.random.PRNGKey(22), (4, 16, 8), dtype=jnp.float32)
    g_ref = jax.grad(lambda z: jnp.sum(jax.lax.top_k(z, k=8)[0] * cot))(rand_x)
    g_got = jax.grad(lambda z: jnp.sum(moe._topk_rank(z, k=8, vals=True)[0] * cot))(rand_x)
    np.testing.assert_array_equal(np.asarray(g_got), np.asarray(g_ref))

  def test_routed_moe_bitwise_parity_deepseek_and_qwen_routing(self):
    cases = (
        dict(
            decoder_block="deepseek",
            routed_score_func="sigmoid",
            routed_bias=True,
            n_routing_groups=8,
            topk_routing_group=4,
            seq_len=16,
        ),
        dict(
            decoder_block="qwen3_moe",
            routed_score_func="softmax",
            routed_bias=False,
            n_routing_groups=-1,
            topk_routing_group=-1,
            seq_len=128,
        ),
    )
    for idx, extra in enumerate(cases):
      seq_len = extra.pop("seq_len")

      def _build(pairwise):
        cfg = pyconfig.initialize(
            [None, get_test_config_path()],
            run_name=f"pairwise_{idx}_{pairwise}",
            enable_checkpointing=False,
            hardware="cpu",
            skip_jax_distributed_system=True,
            dtype="float32",
            weight_dtype="float32",
            sparse_matmul=True,
            megablox=False,
            use_tokamax_gmm=False,
            float32_gate_logits=True,
            moe_router_pairwise_topk=pairwise,
            capacity_factor=-1.0,
            num_experts=64,
            num_experts_per_tok=8,
            base_emb_dim=16,
            base_mlp_dim=16,
            base_moe_mlp_dim=16,
            per_device_batch_size=1,
            max_target_length=seq_len,
            **extra,
        )
        mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
        layer = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            rngs=nnx.Rngs(params=5 + idx),
        )
        return cfg, mesh, layer

      cfg0, mesh0, layer0 = _build(False)
      cfg1, mesh1, layer1 = _build(True)
      gdef0, params, rest0 = nnx.split(layer0, nnx.Param, ...)
      gdef1, _, rest1 = nnx.split(layer1, nnx.Param, ...)

      keys = jax.random.split(jax.random.PRNGKey(30 + idx), 2)
      shape = (jax.device_count(), seq_len, 16)
      x = jax.random.normal(keys[0], shape, dtype=jnp.float32) * 0.25
      cot = jax.random.normal(keys[1], shape, dtype=jnp.float32)

      def _run(cfg, mesh, gdef, rest):
        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

          def _loss(p_, x_):
            out, _, _ = nnx.merge(gdef, p_, rest)(x_)
            return jnp.sum(out * cot), out

          return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(params, x)

      (_, out0), (gp0, gx0) = _run(cfg0, mesh0, gdef0, rest0)
      (_, out1), (gp1, gx1) = _run(cfg1, mesh1, gdef1, rest1)
      np.testing.assert_array_equal(np.asarray(out1), np.asarray(out0))
      np.testing.assert_array_equal(np.asarray(gx1), np.asarray(gx0))
      for l1, l0 in zip(jax.tree.leaves(gp1), jax.tree.leaves(gp0)):
        np.testing.assert_array_equal(np.asarray(l1), np.asarray(l0))

  def test_config_validation_rejects_count_index_math(self):
    with self.assertRaisesRegex(ValueError, "moe_routing_index_math='count'"):
      pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="pairwise_invalid",
          enable_checkpointing=False,
          hardware="cpu",
          skip_jax_distributed_system=True,
          moe_router_pairwise_topk=True,
          moe_routing_index_math="count",
          num_experts=16,
          num_experts_per_tok=4,
      )


if __name__ == "__main__":
  absltest.main()
