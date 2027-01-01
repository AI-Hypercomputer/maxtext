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

"""Unit tests for the same-shape batched Split-Muon optimizer."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.optimizers import optimizers
from maxtext.optimizers.split_muon import (
    MuonFlatExperts,
    MuonSplit,
    _chunk_group_items,
    _newton_schulz,
    orthogonalize,
    scale_by_adam_megatron_eps,
    split_muon,
)
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
from optax.contrib._muon import MuonDimensionNumbers as mdn
from optax.contrib._muon import muon as optax_muon

_NS_COEFFS = (3.4445, -4.7750, 2.0315)


class _TinySubBlock(nnx.Module):
  """Nested sub-module with 2D projections and a 1D scale parameter."""

  def __init__(self):
    self.w0 = nnx.Param(jnp.full((8, 8), 2.0, dtype=jnp.float32), sharding=("embed", "mlp"))
    self.w1 = nnx.Param(jnp.full((8, 8), 2.0, dtype=jnp.float32), sharding=("embed", "mlp"))
    self.scale = nnx.Param(jnp.full((8,), 2.0, dtype=jnp.float32), sharding=("embed",))


class _TinyNNXModel(nnx.Module):
  """Nested NNX model for get_optimizer tests."""

  def __init__(self):
    self.block = _TinySubBlock()
    self.proj = nnx.Param(jnp.full((8, 8), 2.0, dtype=jnp.float32), sharding=("embed", "mlp"))


def _make_multilayer_params():
  rng = np.random.default_rng(42)
  return {
      "layer0": {
          "w_q": jnp.asarray(rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)),
          "w_k": jnp.asarray(rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)),
          "w_out": jnp.asarray(rng.normal(scale=0.1, size=(16, 8)).astype(np.float32)),
          "scale": jnp.asarray(rng.normal(scale=0.1, size=(16,)).astype(np.float32)),
      },
      "layer1": {
          "w_q": jnp.asarray(rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)),
          "w_k": jnp.asarray(rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)),
          "scale": jnp.asarray(rng.normal(scale=0.1, size=(16,)).astype(np.float32)),
      },
  }


def _make_multilayer_specs():
  return {
      "layer0": {
          "w_q": mdn((0,), (1,)),
          "w_k": mdn((0,), (1,)),
          "w_out": mdn((0,), (1,)),
          "scale": None,
      },
      "layer1": {
          "w_q": mdn((0,), (1,)),
          "w_k": mdn((0,), (1,)),
          "scale": None,
      },
  }


class SplitMuonConfigTest(absltest.TestCase):
  """Tests config defaults, validation, and optimizer instantiation."""

  def _init_config(self, *overrides):
    argv = [
        "",
        get_test_config_path(),
        "run_name=split_muon_unit_test",
        "enable_checkpointing=False",
        *overrides,
    ]
    return pyconfig.initialize(argv)

  def test_defaults_opt_in_disabled(self):
    cfg = self._init_config()
    self.assertEqual(cfg.muon_type, "optax_muon")
    self.assertFalse(cfg.muon_batch_orthogonalize)
    self.assertEqual(cfg.muon_batch_max_merged, 65536)

  def test_get_optimizer_split_muon_with_mesh_and_nnx_optimizer(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices: XLA_FLAGS=--xla_force_host_platform_device_count=4")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "tensor"))
    lr = 1e-2
    wd = 0.1
    cfg = self._init_config(
        "opt_type=muon",
        "muon_type=split_muon",
        "muon_batch_orthogonalize=True",
        f"muon_weight_decay={wd}",
        f"adam_weight_decay={wd}",
        "muon_use_adamw_mask=True",
        "adamw_mask=['.*w1.*', '.*scale.*']",
    )
    model = _TinyNNXModel()
    tx = optimizers.get_optimizer(cfg, lambda step: lr, model=model, mesh=mesh)
    nnx_opt = nnx.Optimizer(model, tx, wrt=nnx.Param)

    # Verify weight decay mask with zero gradients: masked leaves (w1, scale) stay unchanged,
    # unmasked leaves (w0, proj) decay by lr * wd * p.
    with jax.set_mesh(mesh):
      params0 = nnx.state(model, nnx.Param)
      zero_grads = jax.tree.map(jnp.zeros_like, params0)
      nnx_opt.update(model, zero_grads)
      params_after_wd = nnx.state(model, nnx.Param)
      np.testing.assert_allclose(params_after_wd["block"]["w1"][...], 2.0, atol=1e-6)
      np.testing.assert_allclose(params_after_wd["block"]["scale"][...], 2.0, atol=1e-6)
      np.testing.assert_allclose(params_after_wd["block"]["w0"][...], 2.0 * (1.0 - lr * wd), atol=1e-6)
      np.testing.assert_allclose(params_after_wd["proj"][...], 2.0 * (1.0 - lr * wd), atol=1e-6)

    # Compare a non-zero gradient step against a direct split_muon reference.
    rng = np.random.default_rng(5)
    model_cmp = _TinyNNXModel()
    tx_cmp = optimizers.get_optimizer(cfg, lambda step: lr, model=model_cmp, mesh=mesh)
    nnx_opt_cmp = nnx.Optimizer(model_cmp, tx_cmp, wrt=nnx.Param)
    init_state = nnx.state(model_cmp, nnx.Param)
    init_params = nnx.to_pure_dict(init_state)
    nnx_grads = jax.tree.map(lambda p: jnp.asarray(rng.normal(size=p.shape).astype(np.float32)), init_state)
    raw_grads = nnx.to_pure_dict(nnx_grads)

    ref_specs = {
        "block": {"w0": mdn((0,), (1,)), "w1": mdn((0,), (1,)), "scale": None},
        "proj": mdn((0,), (1,)),
    }
    ref_mask = {
        "block": {"w0": True, "w1": False, "scale": False},
        "proj": True,
    }
    ref_tx = split_muon(
        learning_rate=lr,
        specs=ref_specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        beta=cfg.muon_beta,
        eps=cfg.adam_eps,
        weight_decay=wd,
        weight_decay_mask=ref_mask,
        mu_dtype=cfg.mu_dtype,
        adam_b1=cfg.adam_b1,
        adam_b2=cfg.adam_b2,
        adam_eps_root=cfg.adam_eps_root,
        adam_weight_decay=wd,
        adam_weight_decay_mask=ref_mask,
        ns_shard_batch=False,
        batch_orthogonalize=False,
    )
    ref_updates, _ = ref_tx.update(raw_grads, ref_tx.init(init_params), init_params)
    ref_params_after = optax.apply_updates(init_params, ref_updates)

    with jax.set_mesh(mesh):
      nnx_opt_cmp.update(model_cmp, nnx_grads)
      actual_after = nnx.to_pure_dict(nnx.state(model_cmp, nnx.Param))
    chex.assert_trees_all_close(actual_after, ref_params_after, atol=1e-5, rtol=1e-5)

    # Also verify update runs cleanly outside an active mesh context (empty abstract mesh).
    nnx_opt_cmp.update(model_cmp, nnx_grads)
    for leaf in jax.tree.leaves(nnx.state(model_cmp, nnx.Param)):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_split_muon_rejects_all_to_all_in_config(self):
    with self.assertRaisesRegex(ValueError, "does not support muon_use_all_to_all"):
      self._init_config(
          "opt_type=muon",
          "muon_type=split_muon",
          "muon_use_all_to_all=True",
      )

  def test_split_muon_only_fields_rejected_for_other_muon_types(self):
    with self.assertRaisesRegex(ValueError, "require muon_type='split_muon'"):
      self._init_config("opt_type=muon", "muon_type=optax_muon", "muon_batch_orthogonalize=True")
    with self.assertRaisesRegex(ValueError, "require muon_type='split_muon'"):
      self._init_config("opt_type=muon", "muon_type=maxtext_muon", "muon_momentum_style=megatron")

  def test_batch_max_merged_ge_one(self):
    with self.assertRaises(ValueError):
      self._init_config("opt_type=muon", "muon_type=split_muon", "muon_batch_max_merged=0")

  def test_split_muon_rejects_split_output_chunks(self):
    cfg = self._init_config("opt_type=muon", "muon_type=split_muon")
    model = _TinyNNXModel()
    with mock.patch.object(optimizers, "get_split_output_chunks_tree", return_value={"w0": 2, "w1": 1, "scale": 1}):
      with self.assertRaisesRegex(ValueError, "split_output_chunks"):
        optimizers.get_optimizer(cfg, lambda step: 1e-2, model=model)

  def test_split_muon_requires_model(self):
    cfg = self._init_config("opt_type=muon", "muon_type=split_muon")
    with self.assertRaisesRegex(ValueError, "Please specify model"):
      optimizers.get_optimizer(cfg, lambda step: 1e-2, model=None)

  def test_invalid_adam_eps_placement_raises(self):
    with self.assertRaisesRegex(ValueError, "adam_eps_placement"):
      split_muon(1e-2, {"w": mdn((0,), (1,))}, ns_coeffs=_NS_COEFFS, adam_eps_placement="invalid")

  def test_invalid_momentum_style_raises(self):
    with self.assertRaisesRegex(ValueError, "momentum_style"):
      split_muon(1e-2, {"w": mdn((0,), (1,))}, ns_coeffs=_NS_COEFFS, momentum_style="invalid")

  def test_muon_split_size_mismatch_raises(self):
    params = {"w": jnp.ones((8, 10), dtype=jnp.float32)}
    specs = {"w": MuonSplit(sizes=(4, 4), dim_nums=(mdn((0,), (1,)), mdn((0,), (1,))))}
    tx = split_muon(1e-2, specs, ns_coeffs=_NS_COEFFS, batch_orthogonalize=True)
    state = tx.init(params)
    with self.assertRaisesRegex(ValueError, "do not add up"):
      tx.update(params, state, params)


class SplitMuonParityAndConvergenceTest(parameterized.TestCase):
  """Tests multi-step parity against optax Muon, batched equivalence, and convergence."""

  def test_matches_optax_muon_and_batched_parity(self):
    params_init = _make_multilayer_params()
    specs = _make_multilayer_specs()

    opt_ref = optax_muon(
        learning_rate=1e-2,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_weight_decay=0.01,
        muon_weight_dimension_numbers=specs,
    )
    opt_unbatched = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_weight_decay=0.01,
        ns_shard_batch=False,
        batch_orthogonalize=False,
    )
    opt_batched = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        beta=0.95,
        eps=1e-8,
        weight_decay=0.01,
        adam_b1=0.9,
        adam_b2=0.999,
        adam_weight_decay=0.01,
        ns_shard_batch=False,
        batch_orthogonalize=True,
        batch_max_merged=2,
    )

    p_ref, s_ref = params_init, opt_ref.init(params_init)
    p_unb, s_unb = params_init, opt_unbatched.init(params_init)
    p_bat, s_bat = params_init, opt_batched.init(params_init)

    for l_ref, l_unb, l_bat in zip(jax.tree.leaves(s_ref), jax.tree.leaves(s_unb), jax.tree.leaves(s_bat), strict=True):
      self.assertEqual(l_ref.shape, l_unb.shape)
      self.assertEqual(l_ref.shape, l_bat.shape)

    @jax.jit
    def step_fn(grads, pr, sr, pu, su, pb, sb):
      ur, sr = opt_ref.update(grads, sr, pr)
      uu, su = opt_unbatched.update(grads, su, pu)
      ub, sb = opt_batched.update(grads, sb, pb)
      return (
          ur,
          uu,
          ub,
          optax.apply_updates(pr, ur),
          sr,
          optax.apply_updates(pu, uu),
          su,
          optax.apply_updates(pb, ub),
          sb,
      )

    rng = np.random.default_rng(123)
    for _ in range(5):
      grads = jax.tree.map(lambda p: jnp.asarray(rng.normal(size=p.shape).astype(np.float32)), params_init)
      u_ref, u_unb, u_bat, p_ref, s_ref, p_unb, s_unb, p_bat, s_bat = step_fn(
          grads, p_ref, s_ref, p_unb, s_unb, p_bat, s_bat
      )
      for leaf in jax.tree.leaves(u_bat):
        self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
      chex.assert_trees_all_close(u_unb, u_ref, atol=1e-5, rtol=1e-5)
      chex.assert_trees_all_close(u_bat, u_unb, atol=1e-5, rtol=1e-5)

    chex.assert_trees_all_close(p_bat, p_ref, atol=1e-5, rtol=1e-5)

  def test_chunk_group_items_bounds_total_batch(self):
    items = [(0, 0, None, 2), (1, 0, None, 2), (2, 0, None, 3), (3, 0, None, 1)]
    chunks = _chunk_group_items(items, max_batch_to_merge=4)
    self.assertLen(chunks, 2)
    self.assertEqual([sum(it[3] for it in c) for c in chunks], [4, 4])

  def test_convergence_on_quadratic_objective(self):
    params = _make_multilayer_params()
    specs = _make_multilayer_specs()
    tx = split_muon(
        learning_rate=2e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        consistent_rms=0.2,
        ns_shard_batch=False,
        batch_orthogonalize=True,
    )
    state = tx.init(params)

    def loss_fn(p):
      return sum(0.5 * jnp.sum(x * x) for x in jax.tree.leaves(p))

    @jax.jit
    def train_step(p, s):
      grads = jax.grad(loss_fn)(p)
      updates, s = tx.update(grads, s, p)
      return optax.apply_updates(p, updates), s

    initial_loss = float(loss_fn(params))
    for _ in range(10):
      params, state = train_step(params, state)
    final_loss = float(loss_fn(params))
    self.assertTrue(np.isfinite(final_loss))
    self.assertLess(final_loss, 0.5 * initial_loss)

  def test_megatron_momentum_and_adam_eps_closed_form_reference(self):
    # Independent closed-form check for scale_by_adam_megatron_eps:
    # u_t = m_t / (sqrt(v_t) + eps) * sqrt(1 - b2^t) / (1 - b1^t)
    b1, b2, eps = 0.9, 0.99, 1e-4
    adam_tx = scale_by_adam_megatron_eps(b1=b1, b2=b2, eps=eps, nesterov=False)
    p0 = {"x": jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32)}
    state = adam_tx.init(p0)
    m_ref = np.zeros(3, dtype=np.float32)
    v_ref = np.zeros(3, dtype=np.float32)
    rng = np.random.default_rng(11)
    for t in range(1, 5):
      g_np = rng.normal(size=(3,)).astype(np.float32)
      u, state = adam_tx.update({"x": jnp.asarray(g_np)}, state, p0)
      m_ref = b1 * m_ref + (1.0 - b1) * g_np
      v_ref = b2 * v_ref + (1.0 - b2) * (g_np**2)
      u_ref = (m_ref / (np.sqrt(v_ref) + eps)) * (np.sqrt(1.0 - b2**t) / (1.0 - b1**t))
      np.testing.assert_allclose(np.asarray(u["x"]), u_ref, atol=1e-5, rtol=1e-5)

    # Independent closed-form check for Megatron Muon momentum:
    # buf_t = beta * buf_{t-1} + g_t; orth_in = g_t + beta * buf_t (nesterov=True)
    beta, lr = 0.9, 0.1
    w0 = {"w": jnp.zeros((4, 4), dtype=jnp.float32)}
    specs = {"w": mdn((0,), (1,))}
    tx = split_muon(
        learning_rate=lr,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        beta=beta,
        eps=1e-7,
        momentum_style="megatron",
        consistent_rms=0.2,
        ns_shard_batch=False,
    )
    st = tx.init(w0)
    buf_ref = np.zeros((4, 4), dtype=np.float32)
    for _ in range(3):
      g_np = rng.normal(size=(4, 4)).astype(np.float32)
      upd, st = tx.update({"w": jnp.asarray(g_np)}, st, w0)
      buf_ref = beta * buf_ref + g_np
      orth_in = g_np + beta * buf_ref
      orth_ref = orthogonalize(jnp.asarray(orth_in), mdn((0,), (1,)), jnp.asarray(_NS_COEFFS), 5, 1e-7, shard_batch=False)
      # consistent_rms=0.2 on square (4, 4) scales by 0.2 * sqrt(4) = 0.4, then -lr.
      expected = -lr * 0.2 * np.sqrt(4.0) * np.asarray(orth_ref)
      np.testing.assert_allclose(np.asarray(upd["w"]), expected, atol=1e-5, rtol=1e-5)

  def test_muon_split_and_flat_experts_batched_parity_and_callable_pspecs(self):
    rng = np.random.default_rng(7)
    params = {
        "mla_a": jnp.asarray(rng.normal(size=(2, 8, 12)).astype(np.float32)),
        "mla_b": jnp.asarray(rng.normal(size=(2, 8, 12)).astype(np.float32)),
        "wi_0": jnp.asarray(rng.normal(size=(16, 8)).astype(np.float32)),
        "wi_1": jnp.asarray(rng.normal(size=(16, 8)).astype(np.float32)),
        "bias": jnp.asarray(rng.normal(size=(8,)).astype(np.float32)),
    }
    specs = {
        "mla_a": MuonSplit(sizes=(4, 8), dim_nums=(mdn((1,), (2,)), mdn((1,), (2,)))),
        "mla_b": MuonSplit(sizes=(4, 8), dim_nums=(mdn((1,), (2,)), mdn((1,), (2,)))),
        "wi_0": MuonFlatExperts(num_experts=4, dim_nums=mdn((1,), (2,))),
        "wi_1": MuonFlatExperts(num_experts=4, dim_nums=mdn((1,), (2,))),
        "bias": None,
    }

    # Callable param_pspecs under an empty abstract mesh must not raise KeyError or RuntimeError.
    def _pspecs_fn(_):
      return {
          "mla_a": P("context", None, None),
          "mla_b": P("context", None, None),
          "wi_0": P(("context", "fsdp"), None),
          "wi_1": P(("context", "fsdp"), None),
          "bias": P(None),
      }

    common = {
        "learning_rate": 1e-2,
        "specs": specs,
        "ns_coeffs": _NS_COEFFS,
        "ns_steps": 5,
        "momentum_style": "megatron",
        "adam_eps_placement": "megatron",
        "ns_shard_batch": False,
        "param_pspecs": _pspecs_fn,
    }
    opt_unb = split_muon(**common, batch_orthogonalize=False)
    opt_bat = split_muon(**common, batch_orthogonalize=True)

    s_unb = opt_unb.init(params)
    s_bat = opt_bat.init(params)
    p_unb, p_bat = params, params

    @jax.jit
    def step_fn(grads, pu, su, pb, sb):
      uu, su = opt_unb.update(grads, su, pu)
      ub, sb = opt_bat.update(grads, sb, pb)
      return uu, ub, optax.apply_updates(pu, uu), su, optax.apply_updates(pb, ub), sb

    for _ in range(3):
      grads = jax.tree.map(lambda p: jnp.asarray(rng.normal(size=p.shape).astype(np.float32)), params)
      u_unb, u_bat, p_unb, s_unb, p_bat, s_bat = step_fn(grads, p_unb, s_unb, p_bat, s_bat)
      chex.assert_trees_all_close(u_bat, u_unb, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(False, True)
  def test_bfloat16_normalization_divides_in_float32(self, eps_in_float32):
    def normalize(x):
      return _newton_schulz(x, jnp.asarray(_NS_COEFFS), 0, 1e-7, eps_in_float32)

    graph = jax.make_jaxpr(normalize)(jax.ShapeDtypeStruct((2, 4, 8), jnp.bfloat16)).jaxpr
    divisions = [e for e in graph.eqns if e.primitive.name == "div"]
    self.assertLen(divisions, 1)
    self.assertTrue(all(v.aval.dtype == jnp.dtype(jnp.float32) for v in divisions[0].invars + divisions[0].outvars))
    self.assertEqual(graph.outvars[0].aval.dtype, jnp.dtype(jnp.bfloat16))

  def test_sharded_batch_matches_unsharded(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices: XLA_FLAGS=--xla_force_host_platform_device_count=4")
    mesh = Mesh(np.array(jax.devices()[:4]), ("fsdp",))
    rng = np.random.default_rng(0)
    for shape in ((8, 16, 12), (6, 16, 12)):
      x = rng.normal(size=shape).astype(np.float32)
      ref = orthogonalize(jnp.asarray(x), mdn((1,), (2,)), jnp.asarray(_NS_COEFFS), 5, 1e-7, shard_batch=False)
      with jax.set_mesh(mesh):
        xs = jax.device_put(x, NamedSharding(mesh, P(None, "fsdp", None)))
        out = jax.jit(lambda v: orthogonalize(v, mdn((1,), (2,)), jnp.asarray(_NS_COEFFS), 5, 1e-7, shard_batch=True))(xs)
      np.testing.assert_allclose(out, ref, atol=1e-5, err_msg=str(shape))

  @parameterized.named_parameters(
      ("auto_axes_sharded", AxisType.Auto, True),
      ("auto_axes_unsharded", AxisType.Auto, False),
      ("explicit_axes_sharded", AxisType.Explicit, True),
  )
  def test_sharded_context_fsdp_batched_parity(self, axis_type, ns_shard_batch):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices: XLA_FLAGS=--xla_force_host_platform_device_count=4")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("context", "fsdp"), axis_types=(axis_type, axis_type))
    rng = np.random.default_rng(99)
    raw_params = {
        "ctx_a": rng.normal(size=(4, 8, 8)).astype(np.float32),
        "ctx_b": rng.normal(size=(4, 8, 8)).astype(np.float32),
        "wi_0": rng.normal(size=(32, 8)).astype(np.float32),
        "wi_1": rng.normal(size=(32, 8)).astype(np.float32),
        "bias": rng.normal(size=(8,)).astype(np.float32),
    }
    raw_grads = {k: rng.normal(size=v.shape).astype(np.float32) for k, v in raw_params.items()}
    specs = {
        "ctx_a": mdn((1,), (2,)),
        "ctx_b": mdn((1,), (2,)),
        "wi_0": MuonFlatExperts(num_experts=8, dim_nums=mdn((1,), (2,))),
        "wi_1": MuonFlatExperts(num_experts=8, dim_nums=mdn((1,), (2,))),
        "bias": None,
    }
    pspecs = {
        "ctx_a": P("context", "fsdp", None),
        "ctx_b": P("context", "fsdp", None),
        "wi_0": P(("context", "fsdp"), None),
        "wi_1": P(("context", "fsdp"), None),
        "bias": P(None),
    }

    # Unsharded, unbatched reference.
    opt_ref = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=False,
        batch_orthogonalize=False,
    )
    p_ref = jax.tree.map(jnp.asarray, raw_params)
    g_ref = jax.tree.map(jnp.asarray, raw_grads)
    u_ref, _ = jax.jit(opt_ref.update)(g_ref, opt_ref.init(p_ref), p_ref)

    opt_sharded = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=ns_shard_batch,
        param_pspecs=pspecs,
        batch_orthogonalize=True,
    )
    with jax.set_mesh(mesh):
      p_sh = jax.tree.map(lambda a, ps: jax.device_put(a, NamedSharding(mesh, ps)), raw_params, pspecs)
      g_sh = jax.tree.map(lambda a, ps: jax.device_put(a, NamedSharding(mesh, ps)), raw_grads, pspecs)
      s_sh = jax.jit(opt_sharded.init)(p_sh)
      u_sh, _ = jax.jit(opt_sharded.update)(g_sh, s_sh, p_sh)
    chex.assert_trees_all_close(u_sh, u_ref, atol=1e-5, rtol=1e-5)

  def test_batched_merges_matmuls_and_flat_experts_zero_collectives(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices: XLA_FLAGS=--xla_force_host_platform_device_count=4")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("context", "fsdp"))
    specs = {
        "wi_0": MuonFlatExperts(num_experts=8, dim_nums=mdn((1,), (2,))),
        "wi_1": MuonFlatExperts(num_experts=8, dim_nums=mdn((1,), (2,))),
    }
    pspecs = {
        "wi_0": P(("context", "fsdp"), None),
        "wi_1": P(("context", "fsdp"), None),
    }
    opt_unbatched = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=True,
        param_pspecs=pspecs,
        batch_orthogonalize=False,
    )
    opt_batched = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=True,
        param_pspecs=pspecs,
        batch_orthogonalize=True,
    )
    with jax.set_mesh(mesh):
      sharding = NamedSharding(mesh, P(("context", "fsdp"), None))
      abs_params = {k: jax.ShapeDtypeStruct((32, 8), jnp.float32, sharding=sharding) for k in ("wi_0", "wi_1")}
      abs_state_unb = jax.eval_shape(opt_unbatched.init, abs_params)
      abs_state_bat = jax.eval_shape(opt_batched.init, abs_params)

      jaxpr_unb = jax.make_jaxpr(opt_unbatched.update)(abs_params, abs_state_unb, abs_params).jaxpr
      jaxpr_bat = jax.make_jaxpr(opt_batched.update)(abs_params, abs_state_bat, abs_params).jaxpr
      dots_unb = sum(1 for e in jaxpr_unb.eqns if e.primitive.name == "dot_general")
      dots_bat = sum(1 for e in jaxpr_bat.eqns if e.primitive.name == "dot_general")
      self.assertLess(dots_bat, dots_unb)

      hlo_bat = jax.jit(opt_batched.update).lower(abs_params, abs_state_bat, abs_params).compile().as_text()
      self.assertNotIn("all-gather(", hlo_bat)
      self.assertNotIn("all-reduce(", hlo_bat)

  def test_mixed_dtype_same_shape_leaves_not_upcast(self):
    rng = np.random.default_rng(17)
    params = {
        "w_bf16": jnp.asarray(rng.normal(size=(8, 8)).astype(np.float32), dtype=jnp.bfloat16),
        "w_f32": jnp.asarray(rng.normal(size=(8, 8)).astype(np.float32), dtype=jnp.float32),
    }
    specs = {"w_bf16": mdn((0,), (1,)), "w_f32": mdn((0,), (1,))}
    tx = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_dtype=None,
        ns_shard_batch=False,
        batch_orthogonalize=True,
    )
    state = tx.init(params)
    jaxpr = jax.make_jaxpr(tx.update)(params, state, params).jaxpr
    # Two separate NS passes (bf16 and f32) instead of concatenating and upcasting bf16 to f32.
    dot_dtypes = {tuple(v.aval.dtype for v in e.invars) for e in jaxpr.eqns if e.primitive.name == "dot_general"}
    self.assertIn((jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)), dot_dtypes)
    self.assertIn((jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)), dot_dtypes)
    updates, _ = jax.jit(tx.update)(params, state, params)
    self.assertEqual(updates["w_bf16"].dtype, jnp.bfloat16)
    self.assertEqual(updates["w_f32"].dtype, jnp.float32)

  def test_flat_experts_indivisible_num_experts_with_out_pspec(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices: XLA_FLAGS=--xla_force_host_platform_device_count=4")
    mesh = Mesh(np.array(jax.devices()[:4]), ("fsdp",))
    rng = np.random.default_rng(21)
    # num_experts=2 is not divisible by fsdp=4, while e * rows = 8 IS divisible by 4.
    raw = {"wi": rng.normal(size=(8, 8)).astype(np.float32)}
    specs = {"wi": MuonFlatExperts(num_experts=2, dim_nums=mdn((1,), (2,)))}
    pspecs = {"wi": P("fsdp", None)}
    opt_ref = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=False,
        batch_orthogonalize=False,
    )
    p_ref = {"wi": jnp.asarray(raw["wi"])}
    u_ref, _ = jax.jit(opt_ref.update)(p_ref, opt_ref.init(p_ref), p_ref)

    opt_sh = split_muon(
        learning_rate=1e-2,
        specs=specs,
        ns_coeffs=_NS_COEFFS,
        ns_steps=5,
        ns_shard_batch=True,
        param_pspecs=pspecs,
        batch_orthogonalize=False,
    )
    with jax.set_mesh(mesh):
      p_sh = {"wi": jax.device_put(raw["wi"], NamedSharding(mesh, P("fsdp", None)))}
      u_sh, _ = jax.jit(opt_sh.update)(p_sh, jax.jit(opt_sh.init)(p_sh), p_sh)
    chex.assert_trees_all_close(u_sh, u_ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
  absltest.main()
