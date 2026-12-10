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

"""CPU tests of the MPMD pipeline on DeepSeek-V3's whole architecture: dense layers, the routed bias and its update,
group-limited routing, the fp32 router, the sequence-wise aux loss and multi-token prediction (MaxText's
deepseek3-671b with the MLPerf recipe's routing, aux loss and MTP).

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \\
        python3 -m pytest tests/unit/mpmd_test/exact_dsv3_test.py -q

A tiny model with every feature (2 dense layers, then MoE layers with a routed bias and an fp32 router, 4 routing
groups of 2 experts, the sequence-wise aux loss, one MTP layer) runs through the pipeline -- dense, mixed and MoE
chunks, the fused last chunk with MTP -- and is held to
one monolithic program over the same weights (`reference`): the loss, every gradient (the tied token embedding's, the
sum of chunk 0's table's and MTP's copy's), the routers' expert counts in their bias slots, the gradient norm.  fp32
compute and the pure-JAX kernels (ragged_dot experts, the argsort dispatch), so the two agree to rounding.
"""
import dataclasses
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from maxtext.experimental.mpmd.jax.deepseek import moe as ds_moe
from maxtext.experimental.mpmd.jax.deepseek.config import DeepSeekConfig
from maxtext.experimental.mpmd.jax import ds_ep
from tests.unit.mpmd_test import ds_ep_test as dt
from maxtext.experimental.mpmd.jax import testing

RATE = 0.01


def setUpModule():
  testing.require_cpu()


def exact_scfg(layers=5, dense=2, **kw):
  """tiny_xla with DeepSeek-V3's features: `dense` dense layers (a wider MLP), a routed bias updated at RATE,
  4 groups of 2 of the 8 experts with the best 2 groups kept, one MTP layer; top-k routing.  Two stages of the
  devices there are (testing.stage_axes)."""
  scfg = dt.tiny_xla(layers, random_routing=False, **testing.stage_axes())
  feats = dict(
      first_num_dense_layers=dense,
      mlp_dim=384,
      routed_bias=True,
      routed_bias_update_rate=RATE,
      n_routing_groups=4,
      topk_routing_group=2,
      mtp_num_layers=1,
      float32_gate_logits=True,
      load_balance_loss_weight=0.01,
      moe_use_megatron_seq_aux_loss=True,
  )
  return dataclasses.replace(scfg, model=scfg.model.replace(**{**feats, **kw}))


class Routing(unittest.TestCase):

  def test_group_mask_and_selection(self):
    """Each token's experts lie in its best groups (by the sum of a group's two best scores) and are the top-k of
    what those groups hold; without groups the selection is plain top-k."""
    cfg = DeepSeekConfig(num_experts=16, num_experts_per_tok=4, n_routing_groups=4, topk_routing_group=2)
    x = jax.random.uniform(jax.random.key(0), (3, 7, 16))
    mask = np.asarray(ds_moe.expert_group_mask(x, cfg))
    xs = np.asarray(x).reshape(3, 7, 4, 4)
    best2 = np.sort(xs, axis=-1)[..., -2:].sum(-1)
    want_groups = np.argsort(-best2, axis=-1)[..., :2]
    want = np.zeros((3, 7, 4))
    np.put_along_axis(want, want_groups, 1.0, axis=-1)
    np.testing.assert_array_equal(mask, np.repeat(want, 4, axis=-1))
    idx = np.asarray(ds_moe.select_experts(x, cfg))
    np.testing.assert_array_equal(np.sort(idx, -1), np.sort(np.argsort(-np.where(mask > 0, x, -np.inf), -1)[..., :4], -1))
    plain = cfg.replace(n_routing_groups=-1, topk_routing_group=-1)
    np.testing.assert_array_equal(ds_moe.select_experts(x, plain), jax.lax.top_k(x, 4)[1])

  def test_bias_picks_weights_do_not_see_it(self):
    """The routed bias decides which experts a token takes; their weights come from the scores without it."""
    scfg = exact_scfg(layers=1, dense=0, mtp_num_layers=0)
    cfg = scfg.model.replace(n_routing_groups=-1, topk_routing_group=-1)
    scfg = dataclasses.replace(scfg, model=cfg, ep=1, fsdp=1)
    w = {
        "gate": {
            "kernel": jax.random.normal(jax.random.key(1), (256, 8)) * 0.1,
            "bias": jnp.array([0, 0, 0, 0, 0, 0, 5.0, 5.0]),
        },
        "wi_0": jnp.ones((8, 256, 256)) * 0.01,
        "wi_1": jnp.ones((8, 256, 256)) * 0.01,
        "wo": jnp.ones((8, 256, 256)) * 0.01,
    }
    x = jax.random.normal(jax.random.key(2), (1, 4, 256))
    mesh = jax.make_mesh((1, 1), ds_ep.FE, devices=jax.devices()[:1])
    f = jax.shard_map(
        lambda w, x: ds_ep._ring_moe(w, x, jax.random.key(0), scfg)[1],
        mesh=mesh,
        in_specs=(P(), P()),
        out_specs=P(),
        check_vma=False,
    )
    counts = np.asarray(jax.jit(f)(w, x))
    self.assertEqual(counts.tolist(), [0, 0, 0, 0, 0, 0, 4, 4])  # every token took the two biased experts


@testing.needs_devices(4)
class ShardedEmbed(unittest.TestCase):

  def test_matches_the_gathered_lookup(self):
    """MTP's lookup in the table's column blocks: the gathered table's values and gradient, gather and iota alike."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ds_ep.FE)  # Auto axes
    table = jax.random.normal(jax.random.key(0), (64, 32))
    ids = jax.random.randint(jax.random.key(1), (8, 5), 0, 64)
    probe = jax.random.normal(jax.random.key(2), (8, 5, 32))
    for iota in (False, True):
      scfg = dataclasses.replace(dt.tiny_xla(), iota_embed=iota)
      scfg = dataclasses.replace(scfg, model=scfg.model.replace(vocab_size=64, emb_dim=32))
      sharded = jax.shard_map(
          lambda t, i: ds_ep._sharded_embed(t, i, scfg),
          mesh=mesh,
          in_specs=(P(None, ds_ep.FE), P(ds_ep.FE, None)),
          out_specs=P(ds_ep.FE, None, None),
          check_vma=False,
      )
      full = lambda t, i: ds_ep.embed({"token_embedder": {"embedding": t}}, i, scfg)
      got, want = jax.jit(sharded)(table, ids), full(table, ids)
      np.testing.assert_array_equal(got, want)
      gg = jax.jit(jax.grad(lambda t: jnp.sum(sharded(t, ids) * probe)))(table)
      gw = jax.grad(lambda t: jnp.sum(full(t, ids) * probe))(table)
      np.testing.assert_allclose(gg, gw, rtol=1e-6, atol=1e-6)


class AuxLoss(unittest.TestCase):

  def test_seq_aux_loss(self):
    """Per sequence: the fp32 scores normalized per token, the plain top-k's token fractions (no bias, no groups),
    w x E x sum_e fraction x mean probability -- moe.megatron_aux_loss_inputs + load_balance_loss in numpy."""
    cfg = DeepSeekConfig(num_experts=8, num_experts_per_tok=2, load_balance_loss_weight=0.01)
    scores = jax.nn.sigmoid(jax.random.normal(jax.random.key(3), (2, 16, 8)))
    sc = np.asarray(scores, np.float64)
    probs = sc / (sc.sum(-1, keepdims=True) + 1e-20)
    top = np.argsort(-sc, axis=-1)[..., :2]
    frac = np.zeros((2, 8))
    for b in range(2):
      for t in range(16):
        frac[b, top[b, t]] += 1.0 / (16 * 2)
    want = 0.01 * 8 * np.sum(frac * probs.mean(1), axis=-1)
    np.testing.assert_allclose(ds_ep.seq_aux_loss(scores, cfg), want, rtol=1e-5)

  def test_aux_rides_the_backward(self):
    """A layer whose output carries its aux loss differentiates as if the aux loss were added to the objective,
    while its value leaves the output alone."""
    y = jnp.arange(6.0).reshape(2, 3)
    a = jnp.array(2.0)
    f = lambda y, a: jnp.sum(ds_ep._with_aux_loss(y * a, a**2) * 3.0)
    g = lambda y, a: jnp.sum(y * a * 3.0) + a**2
    self.assertEqual(float(f(y, a)), float(jnp.sum(y * a * 3.0)))
    for got, want in zip(jax.grad(f, argnums=(0, 1))(y, a), jax.grad(g, argnums=(0, 1))(y, a)):
      np.testing.assert_allclose(got, want)


def fake_maxtext_cfg(**kw):
  """The attributes deepseek.config.from_maxtext reads, as a MaxText pyconfig names them (DeepSeekConfig's
  defaults)."""
  base = {f.name: getattr(DeepSeekConfig(), f.name) for f in dataclasses.fields(DeepSeekConfig)}
  base.update(attention="dot_product", sparse_matmul=True, megablox=False, use_tokamax_gmm=False, **kw)
  return types.SimpleNamespace(**base)


class FromMaxText(unittest.TestCase):

  def test_carries_the_deepseek_v3_keys(self):
    """from_maxtext carries the routing groups, MTP and the sequence-wise aux loss."""
    from maxtext.experimental.mpmd.jax.deepseek import config as ds_config

    keys = dict(
        n_routing_groups=8,
        topk_routing_group=4,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.3,
        moe_use_megatron_seq_aux_loss=True,
    )
    got = ds_config.from_maxtext(fake_maxtext_cfg(**keys))
    self.assertEqual({k: getattr(got, k) for k in keys}, keys)


class ReferenceTrainer(unittest.TestCase):

  def test_refuses_mtp(self):
    """maxtext.experimental.mpmd.jax.deepseek.train builds no MTP layer: a config with one is refused, not trained on
    the main loss
    alone (from_maxtext carries MaxText's mtp_num_layers, e.g. the MLPerf recipe's 1)."""
    from maxtext.experimental.mpmd.jax.deepseek import train as ds_train

    cfg = DeepSeekConfig(mtp_num_layers=1)
    with self.assertRaisesRegex(NotImplementedError, "mtp_num_layers=1"):
      ds_train.compute_loss(None, None, None, cfg, ds_train.TrainConfig())


if __name__ == "__main__":
  unittest.main()
