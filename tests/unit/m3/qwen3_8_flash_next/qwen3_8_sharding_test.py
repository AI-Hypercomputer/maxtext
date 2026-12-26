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

"""Sharding of Qwen3.8-Flash-Next: annotations, placement on a mesh, and unchanged numerics.

`sharding_test.py` covers the `DefaultSharding` rules in isolation. This file checks that the model uses them: every
parameter carries a resolved `out_sharding`, parameters land on the mesh as the rules say, the scanned cycle keeps the
placement, and a model built on a mesh computes what the same weights compute on one device. Multi-device cases need
four devices (CI runs the CPU suite with `--xla_force_host_platform_device_count=4`).
"""

import math
from unittest import mock
import warnings

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig  # pylint: disable=no-name-in-module
from maxtext.m3 import models as m3_models  # pylint: disable=no-name-in-module
from maxtext.m3.infra import remat as m3_remat  # pylint: disable=no-name-in-module
from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=no-name-in-module
from maxtext.m3.core import kernels as m3_kernels  # pylint: disable=no-name-in-module
from maxtext.m3.core.sharding import create_mesh, DefaultSharding, EPasCP, TensorType  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module
from maxtext.utils import globals as maxtext_globals  # pylint: disable=no-name-in-module
from tests.utils import m3_test_utils
import numpy as np

_DENSE_FSDP = ("fsdp", "fsdp_transpose", "context", "expert")
_CONV_FSDP = ("fsdp", "fsdp_transpose", "expert")
_EXPERT_FSDP = ("fsdp", "fsdp_transpose", "context")
_TP = ("tensor", "tensor_sequence")


def _mini_config(**overrides):
  """Compact `qwen3.8-flash-next`: one four-layer cycle (three GDN layers, one QSA layer), PLE, and an MTP block."""
  return m3_test_utils.tiny_config(
      "qwen3.8-flash-next",
      use_m3=True,
      **{
          "scan_layers": False,
          "remat_policy": "none",
          "dtype": "float32",
          "weight_dtype": "float32",
          "packing": False,
          "context_parallel_load_balance": False,
          "run_name": "qwen3_8_sharding_test",
          **overrides,
      },
  )


def _params(model):
  """`{path: variable}` for every `nnx.Param`."""
  return {"/".join(map(str, path)): var for path, var in nnx.to_flat_state(nnx.state(model, nnx.Param))}


def _shard_shape(var):
  value = var[...]
  return value.sharding.shard_shape(value.shape)


def _shard_fraction(var) -> float:
  return math.prod(_shard_shape(var)) / var[...].size


class _DataOnlyBatch(DefaultSharding):
  """A strategy that puts the batch on `data` alone."""

  def map_axis(self, axis, tensor_name, tensor_type):
    if axis == "batch" and tensor_type == TensorType.ACTIVATION:
      return "data"
    return super().map_axis(axis, tensor_name, tensor_type)


class AnnotationTest(absltest.TestCase):
  """Construction on one device: every tensor resolves, and resolves to the axes the strategy names."""

  def setUp(self):
    super().setUp()
    self.mesh = create_mesh(devices=jax.devices()[:1])

  def test_every_parameter_carries_a_resolved_sharding(self):
    for scan_layers in (False, True):
      model = m3_models.create_model(_mini_config(scan_layers=scan_layers), self.mesh, rngs=nnx.Rngs(0))
      params = _params(model)
      self.assertNotEmpty(params)
      for path, var in params.items():
        spec = var.get_metadata().get("out_sharding")
        self.assertIsInstance(spec, P, f"{path} has no resolved out_sharding: {var.get_metadata()}")
        self.assertLen(spec, var[...].ndim, path)
        self.assertEqual(var[...].sharding.spec, spec, f"{path} is not placed as its out_sharding says")
        # Placement ends with construction, so variables rebuilt from this metadata need no mesh.
        self.assertFalse(var.get_metadata().get("eager_sharding"), f"{path} still re-places on rebuild")

  def test_weights_name_the_strategy_axes(self):
    params = _params(m3_models.create_model(_mini_config(), self.mesh, rngs=nnx.Rngs(0)))
    gdn, qsa, ple = "decoder/first_cycle/gdn_0", "decoder/first_cycle/qsa_3/self_attn", "decoder/first_cycle/gdn_1/ple"
    expected = {
        "decoder/token_embedder/embedding": P(_TP, _DENSE_FSDP),
        "lm_head/kernel": P(_DENSE_FSDP, _TP),
        # Hyper-connections: the concatenated stream dimension is the model dimension.
        f"{gdn}/attn_hyper_connection/input_mix_weight_down/kernel": P(_DENSE_FSDP, None),
        f"{gdn}/attn_hyper_connection/input_mix_weight_up/kernel": P(None, _DENSE_FSDP),
        f"{gdn}/attn_hyper_connection/block_inject_weight/kernel": P(_DENSE_FSDP, None),
        f"{gdn}/attn_hyper_connection/hc_norm/scale": P(None),
        # Gated DeltaNet: FSDP only, the fused projections have no head-major dimension for `tensor`.
        f"{gdn}/linear_attn/in_proj_qkv/kernel": P(_DENSE_FSDP, None),
        f"{gdn}/linear_attn/in_proj_z/kernel": P(_DENSE_FSDP, None),
        f"{gdn}/linear_attn/conv1d/kernel": P(None, None, _CONV_FSDP),
        f"{gdn}/linear_attn/out_proj/kernel": P(None, _DENSE_FSDP),
        f"{gdn}/linear_attn/A_log": P(None),
        # Sparse attention: heads over `tensor`, the indexer over FSDP.
        f"{qsa}/q_proj/kernel": P(_DENSE_FSDP, _TP),
        f"{qsa}/k_proj/kernel": P(_DENSE_FSDP, _TP),
        f"{qsa}/o_proj/kernel": P(_TP, _DENSE_FSDP),
        f"{qsa}/indexer/index_qk_proj/kernel": P(_DENSE_FSDP, None),
        f"{qsa}/q_norm/scale": P(None),
        # MoE: routed experts over `expert`, 4D gate_up_proj and down_proj over `_TP`, shared expert like a dense MLP.
        f"{gdn}/mlp/experts/gate_up_proj": P("expert", _EXPERT_FSDP, None, _TP),
        f"{gdn}/mlp/experts/down_proj": P("expert", _TP, _EXPERT_FSDP),
        f"{gdn}/mlp/gate/linear/kernel": P(_DENSE_FSDP, None),
        f"{gdn}/mlp/shared_expert/gate_proj/kernel": P(_DENSE_FSDP, _TP),
        f"{gdn}/mlp/shared_expert/down_proj/kernel": P(_TP, _DENSE_FSDP),
        # PLE: the hashed n-gram table shards over its rows.
        f"{ple}/ple_embedding/ngram_embedding/embedding": P(_DENSE_FSDP, None),
        f"{ple}/conv1d/kernel": P(None, None, _CONV_FSDP),
        f"{ple}/key_proj/kernel": P(_DENSE_FSDP, None),
        "mtp/fc_hidden/kernel": P(_DENSE_FSDP, None),
    }
    for path, spec in expected.items():
      self.assertEqual(params[path].get_metadata()["out_sharding"], spec, path)

  def test_scanned_cycle_leaves_the_cycle_axis_unsharded(self):
    config = _mini_config(scan_layers=True, base_num_decoder_layers=12)
    params = _params(m3_models.create_model(config, self.mesh, rngs=nnx.Rngs(0)))
    cycle = "decoder/cycles/gdn_0"
    kernel = params[f"{cycle}/linear_attn/in_proj_qkv/kernel"]
    self.assertEqual(kernel[...].shape[0], 2)
    self.assertEqual(kernel.get_metadata()["out_sharding"], P(None, _DENSE_FSDP, None))
    self.assertEqual(
        params[f"{cycle}/mlp/experts/gate_up_proj"].get_metadata()["out_sharding"],
        P(None, "expert", _EXPERT_FSDP, None, _TP),
    )
    self.assertEqual(
        params[f"{cycle}/mlp/experts/down_proj"].get_metadata()["out_sharding"], P(None, "expert", _TP, _EXPERT_FSDP)
    )
    self.assertEqual(params[f"{cycle}/linear_attn/norm/scale"].get_metadata()["out_sharding"], P(None, None))
    # The PLE layer stays in `first_cycle` and keeps its unstacked spec.
    self.assertEqual(
        params["decoder/first_cycle/gdn_1/ple/ple_embedding/ngram_embedding/embedding"].get_metadata()["out_sharding"],
        P(_DENSE_FSDP, None),
    )

  def test_construction_without_a_mesh_records_the_logical_spec(self):
    """Building without a mesh fails closed unless opted in via `allow_unsharded_construction()`."""
    self.assertTrue(jax.sharding.get_abstract_mesh().empty)
    with self.assertRaisesRegex(ValueError, "mesh"):
      m3_models.create_model(_mini_config(), mesh=None, rngs=nnx.Rngs(0))
    with self.assertRaisesRegex(ValueError, "mesh"):
      modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(_mini_config(), mesh=None, rngs=nnx.Rngs(0))
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always", UserWarning)
      with m3_sharding.allow_unsharded_construction():
        params = _params(m3_models.create_model(_mini_config(), mesh=None, rngs=nnx.Rngs(0)))
    self.assertTrue(any("allow_unsharded_construction" in str(w.message) for w in caught))
    for path, var in params.items():
      self.assertLen(var.get_metadata()["out_sharding"], var[...].ndim, path)
    self.assertEqual(
        params["decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv/kernel"].get_metadata()["out_sharding"],
        P(_DENSE_FSDP, None),
    )


class PlacementTest(absltest.TestCase):
  """Construction on a multi-device mesh: where the bytes go, and that the numbers do not move."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"needs 4 devices, found {jax.device_count()}")
    self.devices = jax.devices()[:4]

  def _model(self, mesh, **overrides):
    return m3_models.create_model(_mini_config(**overrides), mesh, rngs=nnx.Rngs(0))

  def test_fsdp_splits_every_weight_matrix_and_replicates_norms(self):
    params = _params(self._model(create_mesh(ici={"fsdp": -1}, devices=self.devices)))
    for path, var in params.items():
      if var[...].ndim == 1:
        self.assertEqual(_shard_fraction(var), 1.0, path)
      else:
        self.assertAlmostEqual(_shard_fraction(var), 1 / 4, msg=path)

  def test_tensor_parallelism_splits_heads_mlp_and_vocab(self):
    params = _params(self._model(create_mesh(ici={"fsdp": -1, "tensor": 2}, devices=self.devices)))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/qsa_3/self_attn/q_proj/kernel"]), (32, 128))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/qsa_3/self_attn/o_proj/kernel"]), (64, 32))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/mlp/shared_expert/gate_proj/kernel"]), (32, 16))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/mlp/experts/gate_up_proj"]), (4, 32, 2, 16))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/mlp/experts/down_proj"]), (4, 16, 32))
    self.assertEqual(_shard_shape(params["decoder/token_embedder/embedding"]), (128, 32))
    self.assertEqual(_shard_shape(params["lm_head/kernel"]), (32, 128))
    # Gated DeltaNet has no `tensor` dimension, so it stays FSDP-only.
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv/kernel"]), (32, 96))

  def test_expert_axis_splits_the_routed_experts(self):
    params = _params(self._model(create_mesh(ici={"fsdp": -1, "expert": 2}, devices=self.devices)))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/mlp/experts/gate_up_proj"]), (2, 32, 2, 32))
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/mlp/experts/down_proj"]), (2, 32, 32))
    # A dense weight spends the `expert` axis on its model dimension.
    self.assertEqual(_shard_shape(params["decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv/kernel"]), (16, 96))

  def test_scan_keeps_the_placement(self):
    mesh = create_mesh(ici={"fsdp": -1}, devices=self.devices)
    params = _params(self._model(mesh, scan_layers=True, base_num_decoder_layers=12))
    kernel = params["decoder/cycles/gdn_0/linear_attn/in_proj_qkv/kernel"]
    self.assertEqual(_shard_shape(kernel), (2, 16, 96))
    self.assertAlmostEqual(
        _shard_fraction(params["decoder/first_cycle/gdn_1/ple/ple_embedding/ngram_embedding/embedding"]), 1 / 4
    )

  def test_dimension_the_mesh_cannot_divide_fails_loudly(self):
    """Six experts do not divide over `expert=4`: eager placement fails loud instead of silently replicating."""
    mesh = create_mesh(ici={"expert": -1}, devices=self.devices)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      with self.assertRaises(ValueError):
        modeling_qwen3_8_flash_next.Qwen3_8Experts(
            num_experts=6, emb_dim=64, moe_mlp_dim=32, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0)
        )

  def test_sharded_model_matches_single_device(self):
    """The annotations move bytes, not numbers: loss and gradients match the same weights on one device.

    FSDP and tensor parallelism are checked on separate meshes. On a mesh that shards the batch over only some of its
    axes (`fsdp=2, tensor=2`), the kernel gradient of a depthwise convolution comes back doubled with JAX 0.11.1 on
    CPU, with or without these annotations, so that combination cannot be compared here.
    """
    single_mesh = create_mesh(devices=self.devices[:1])
    plain = m3_models.create_model(_mini_config(), single_mesh, rngs=nnx.Rngs(0))
    plain_params = _params(plain)
    tokens = jax.random.randint(jax.random.key(1), (4, 16), 4, 256, dtype=jnp.int32)
    targets = jnp.roll(tokens, -1, axis=-1)
    segment_ids = jnp.ones((4, 16), dtype=jnp.int32).at[:, 8:].set(2)

    def loss_fn(model):
      loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
          model, tokens, targets, segment_ids=segment_ids, router_aux_coeff=0.01
      )
      return loss

    for ici in ({"fsdp": -1}, {"tensor": -1}):
      mesh = create_mesh(ici=ici, devices=self.devices)
      sharded = self._model(mesh)
      for path, var in _params(sharded).items():
        plain_params[path].set_value(jnp.asarray(np.asarray(var[...])))
      with jax.set_mesh(mesh):
        loss_sharded, grads_sharded = nnx.jit(nnx.value_and_grad(loss_fn))(sharded)
      with jax.set_mesh(single_mesh):
        loss_plain, grads_plain = nnx.jit(nnx.value_and_grad(loss_fn))(plain)
      np.testing.assert_allclose(loss_sharded, loss_plain, rtol=1e-5, err_msg=str(ici))
      grads_plain = {"/".join(map(str, path)): var[...] for path, var in nnx.to_flat_state(grads_plain)}
      for path, var in nnx.to_flat_state(grads_sharded):
        name = "/".join(map(str, path))
        # Partitioned and single-device programs accumulate in different orders, so allow fp32 noise.
        np.testing.assert_allclose(var[...], grads_plain[name], atol=3e-4, rtol=3e-4, err_msg=f"{ici} {name}")

  def test_gradients_match_with_inputs_sharded_on_batch_and_sequence(self):
    """Inputs placed the way the training loop places them, batch on `fsdp` and sequence on `context`."""
    mesh = create_mesh(ici={"fsdp": 2, "context": 2}, devices=self.devices)
    single_mesh = create_mesh(devices=self.devices[:1])
    sharded = self._model(mesh)
    plain = m3_models.create_model(_mini_config(), single_mesh, rngs=nnx.Rngs(0))
    plain_params = _params(plain)
    for path, var in _params(sharded).items():
      plain_params[path].set_value(jnp.asarray(np.asarray(var[...])))
    tokens = jax.random.randint(jax.random.key(1), (4, 32), 4, 256, dtype=jnp.int32)
    segment_ids = jnp.ones((4, 32), dtype=jnp.int32)

    def loss_fn(model, tokens, segment_ids):
      loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
          model, tokens, jnp.roll(tokens, -1, axis=-1), segment_ids=segment_ids, router_aux_coeff=0.01
      )
      return loss

    with jax.set_mesh(single_mesh):
      loss_plain, grads_plain = nnx.jit(nnx.value_and_grad(loss_fn))(plain, tokens, segment_ids)
    placed = jax.sharding.NamedSharding(mesh, P("fsdp", "context"))
    with jax.set_mesh(mesh):
      loss_sharded, grads_sharded = nnx.jit(nnx.value_and_grad(loss_fn))(
          sharded, jax.device_put(tokens, placed), jax.device_put(segment_ids, placed)
      )
    np.testing.assert_allclose(loss_sharded, loss_plain, rtol=1e-5)
    grads_plain = {"/".join(map(str, path)): var[...] for path, var in nnx.to_flat_state(grads_plain)}
    self.assertGreater(float(jnp.linalg.norm(grads_plain["mtp/fc_hidden/kernel"])), 0.0)
    for path, var in nnx.to_flat_state(grads_sharded):
      name = "/".join(map(str, path))
      np.testing.assert_allclose(var[...], grads_plain[name], atol=1e-4, rtol=1e-4, err_msg=name)

  def test_batch_axes_follow_the_strategy(self):
    """Activations are constrained through the strategy's `batch` axis, not a hard-coded list of mesh axes."""
    mesh = create_mesh(ici={"data": 2, "fsdp": 2}, devices=self.devices)
    with jax.set_mesh(mesh):
      self.assertEqual(modeling_qwen3_8_flash_next.get_batch_mesh_axes(), ("data", "fsdp"))
      self.assertEqual(modeling_qwen3_8_flash_next.get_batch_mesh_axes(_DataOnlyBatch()), ("data",))

      def constrained(batch, sharding):
        fn = lambda x: modeling_qwen3_8_flash_next.shard_batch(x, sharding)  # pylint: disable=unnecessary-lambda-assignment
        return "sharding_constraint" in str(jax.make_jaxpr(fn)(jnp.zeros((batch, 16))))

      # Two rows divide over `data=2` but not over `data=2 x fsdp=2`.
      self.assertTrue(constrained(4, None))
      self.assertFalse(constrained(2, None))
      self.assertTrue(constrained(2, _DataOnlyBatch()))

  def test_legacy_driver_sees_the_annotations(self):
    """`create_nnx_abstract_model` (the `from_pretrained` / training-engine path) places parameters by the specs."""
    from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel

    mesh = create_mesh(ici={"fsdp": -1}, devices=self.devices)
    _, abstract = model_creation_utils.create_nnx_abstract_model(_mini_config(), mesh)
    state = {"/".join(map(str, p)): v for p, v in nnx.to_flat_state(nnx.state(abstract, nnx.Param))}
    kernel = state["decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv/kernel"]
    self.assertEqual(kernel.get_metadata()["out_sharding"], P(_DENSE_FSDP, None))
    self.assertEqual(kernel.get_value().sharding.spec, P(_DENSE_FSDP, None))
    self.assertEqual(
        state["decoder/first_cycle/gdn_0/mlp/experts/gate_up_proj"].get_value().sharding.spec,
        P("expert", _EXPERT_FSDP, None, _TP),
    )
    self.assertEqual(state["decoder/first_cycle/gdn_0/linear_attn/norm/scale"].get_value().sharding.spec, P(None))


def _grads(fn, *args):
  """`(value, flat gradients)` of `fn` over an NNX model, under `nnx.jit`."""
  value, grads = nnx.jit(nnx.value_and_grad(fn))(*args)
  return value, {"/".join(map(str, path)): var[...] for path, var in nnx.to_flat_state(grads)}


class SequenceShardingTest(absltest.TestCase):
  """The sequence stays sharded through the model, on `context` and, with EP = CP, on `expert`."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"needs 4 devices, found {jax.device_count()}")
    self.devices = jax.devices()[:4]

  def test_ep_as_cp_pyconfig_rules_and_input_data_sharding(self):
    """Verifies pyconfig EPasCP syncs train/eval input sharding and loss logical_axis_rules under fractional batch."""
    from flax.linen import logical_axis_rules  # pylint: disable=import-outside-toplevel
    import os  # pylint: disable=import-outside-toplevel
    from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel
    from maxtext.utils import sharding as max_sharding  # pylint: disable=import-outside-toplevel

    cfg = pyconfig.initialize(
        [
            "",
            os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "base.yml"),
            "model_name=qwen3.8-flash-next",
            "override_model_config=True",
            "use_m3_model=True",
            "sharding_preset=ep_as_cp",
            "per_device_batch_size=0.5",
            "max_target_length=64",
            "ici_fsdp_parallelism=2",
            "ici_expert_parallelism=2",
            "dataset_type=synthetic",
            "enable_checkpointing=False",
        ]
    )
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices[:4])
    shd_none = max_sharding.get_input_data_sharding(cfg, mesh)
    shd_train = max_sharding.get_input_data_sharding(cfg, mesh, rules=cfg.logical_axis_rules)
    shd_eval = max_sharding.get_input_data_sharding(cfg, mesh, rules=cfg.logical_axis_rules_for_eval)
    self.assertEqual(shd_none.spec, P("fsdp", "expert"))
    self.assertEqual(shd_train.spec, P("fsdp", "expert"))
    self.assertEqual(shd_eval.spec, P("fsdp", "expert"))
    rules_map = {r[0]: r[1] for r in cfg.logical_axis_rules if len(r) >= 2}
    self.assertNotIn("expert", rules_map["activation_embed_and_logits_batch"])
    self.assertIn("expert", rules_map["activation_length"])
    self.assertEqual(cfg.logical_axis_rules_for_eval, cfg.logical_axis_rules)
    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      shaped = maxtext_utils.get_shaped_batch(cfg, batch_sharding=shd_none)
      self.assertEqual(shaped["inputs"].shape, (cfg.global_batch_size_to_load, 64))
      self.assertEqual(shd_none.shard_shape(shaped["inputs"].shape), (cfg.global_batch_size_to_load // 2, 32))
      xent_dummy = jnp.ones((cfg.micro_batch_size_to_train_on, 64), dtype=jnp.float32)
      xent_sharded = jax.jit(
          lambda t: max_sharding.maybe_shard_with_logical(
              t,
              ("activation_embed_and_logits_batch", "activation_length"),
              mesh,
              cfg.shard_mode,
          )
      )(xent_dummy)
      self.assertEqual(xent_sharded.sharding.shard_shape(xent_sharded.shape), (cfg.micro_batch_size_to_train_on // 2, 32))

  def test_length_axes_follow_the_strategy(self):
    ecp = EPasCP()
    with jax.set_mesh(create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)):
      self.assertEqual(modeling_qwen3_8_flash_next.get_length_mesh_axes(), ())
      self.assertEqual(modeling_qwen3_8_flash_next.get_batch_mesh_axes(), ("fsdp", "expert"))
      self.assertEqual(modeling_qwen3_8_flash_next.get_length_mesh_axes(ecp), ("expert",))
      self.assertEqual(modeling_qwen3_8_flash_next.get_batch_mesh_axes(ecp), ("fsdp",))

      def placed(shape, sharding):
        out = jax.jit(lambda x: modeling_qwen3_8_flash_next.shard_batch(x * 2.0, sharding))(jnp.ones(shape))
        return out.sharding.shard_shape(out.shape)

      self.assertEqual(placed((4, 16, 8), None), (1, 16, 8))
      self.assertEqual(placed((4, 16, 8), ecp), (2, 8, 8))
      # A sequence the shards cannot divide stays whole; the batch is still split.
      self.assertEqual(placed((4, 15, 8), ecp), (2, 15, 8))
      # A batch the shards cannot divide stays whole; the sequence is still split.
      self.assertEqual(placed((3, 16, 8), ecp), (3, 8, 8))

  def test_context_parallel_delta_rule_matches_the_unsharded_rule(self):
    """Values and gradients of the sharded recurrence equal the single-device chunked rule."""
    b, s, h, d_k, d_v, chunk = 2, 64, 2, 8, 12, 8
    keys = jax.random.split(jax.random.key(0), 5)
    inputs = (
        jax.random.normal(keys[0], (b, s, h, d_k)),
        jax.random.normal(keys[1], (b, s, h, d_k)),
        jax.random.normal(keys[2], (b, s, h, d_v)),
        -jax.nn.softplus(jax.random.normal(keys[3], (b, s, h))),
        jax.nn.sigmoid(jax.random.normal(keys[4], (b, s, h))),
    )
    cotangent = jax.random.normal(jax.random.key(1), (b, s, h, d_v))

    def unsharded(*args):
      out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(*args, chunk_size=chunk)
      return jnp.sum(out * cotangent), out

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(unsharded, argnums=(0, 1, 2, 3, 4), has_aux=True))(*inputs)

    for ici, batch_axes, length_axes in (
        ({"context": 4}, (), ("context",)),
        ({"fsdp": 2, "context": 2}, ("fsdp",), ("context",)),
        ({"context": 2, "expert": 2}, (), ("context", "expert")),
    ):
      mesh = create_mesh(ici=ici, devices=self.devices)

      def sharded(*args, batch_axes=batch_axes, length_axes=length_axes):
        out = m3_kernels.context_parallel_chunk_gated_delta_rule(
            *args, batch_axes=batch_axes, length_axes=length_axes, chunk_size=chunk
        )
        return jnp.sum(out * cotangent), out

      with jax.set_mesh(mesh):
        (_, out), grads = jax.jit(jax.value_and_grad(sharded, argnums=(0, 1, 2, 3, 4), has_aux=True))(*inputs)
        self.assertEqual(out.sharding.shard_shape(out.shape)[1], s // 4 if not batch_axes else s // 2, str(ici))
        with self.assertRaisesRegex(ValueError, "multiple of"):
          # 4 or 2 sequence shards of 12 tokens are not whole chunks of 8.
          sharded(*(x[:, : 12 * math.prod(mesh.shape[ax] for ax in length_axes)] for x in inputs))
      np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-4, err_msg=str(ici))
      for got, ref in zip(grads, ref_grads):
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-4, err_msg=str(ici))

  def test_multi_axis_context_parallel_delta_rule_uses_point_to_point_collectives(self):
    """Multi-axis CP composes shard states with `ppermute` (no all-gather/reduce-scatter), even if axes are reordered."""
    b, s, h, d_k, d_v, chunk = 1, 32, 2, 8, 8, 8
    specs = (
        jax.ShapeDtypeStruct((b, s, h, d_k), jnp.float32),
        jax.ShapeDtypeStruct((b, s, h, d_k), jnp.float32),
        jax.ShapeDtypeStruct((b, s, h, d_v), jnp.float32),
        jax.ShapeDtypeStruct((b, s, h), jnp.float32),
        jax.ShapeDtypeStruct((b, s, h), jnp.float32),
        jax.ShapeDtypeStruct((b, s), jnp.int32),
    )

    for length_axes in (("context", "expert"), ("expert", "context")):

      def loss(q, k, v, g, beta, seg, la=length_axes):
        out = m3_kernels.context_parallel_chunk_gated_delta_rule(
            q, k, v, g, beta, batch_axes=(), length_axes=la, chunk_size=chunk, segment_ids=seg
        )
        return jnp.sum(out**2)

      mesh = create_mesh(ici={"context": 2, "expert": 2}, devices=self.devices)
      with jax.set_mesh(mesh):
        hlo = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4))).lower(*specs).compile().as_text()
      self.assertNotRegex(hlo, r"\b(all-gather|reduce-scatter)(?:-start)?\(", str(length_axes))
      self.assertRegex(hlo, r"\bcollective-permute(?:-start)?\(", str(length_axes))

  def test_context_parallel_reordered_length_axes_parity(self):
    """GDN and causal conv1d match unsharded references when `length_axes` is not in `mesh.axis_names` order."""
    b, s, h, d_k, d_v, chunk = 1, 32, 2, 8, 8, 8
    keys = jax.random.split(jax.random.key(7), 7)
    inputs = (
        jax.random.normal(keys[0], (b, s, h, d_k)),
        jax.random.normal(keys[1], (b, s, h, d_k)),
        jax.random.normal(keys[2], (b, s, h, d_v)),
        -jax.nn.softplus(jax.random.normal(keys[3], (b, s, h))),
        jax.nn.sigmoid(jax.random.normal(keys[4], (b, s, h))),
    )
    seg = jnp.ones((b, s), jnp.int32).at[:, 13:].set(2)
    cot = jax.random.normal(keys[5], (b, s, h, d_v))

    def ref_gdn(*args):
      out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(*args, chunk_size=chunk, segment_ids=seg)
      return jnp.sum(out * cot), out

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(ref_gdn, argnums=(0, 1, 2, 3, 4), has_aux=True))(*inputs)

    # Mesh declares ("context", "expert"), while length_axes reverses them to ("expert", "context").
    mesh = create_mesh(ici={"context": 2, "expert": 2}, devices=self.devices)
    with jax.set_mesh(mesh):

      def sharded_gdn(*args):
        out = m3_kernels.context_parallel_chunk_gated_delta_rule(
            *args, batch_axes=(), length_axes=("expert", "context"), chunk_size=chunk, segment_ids=seg
        )
        return jnp.sum(out * cot), out

      (_, out), grads = jax.jit(jax.value_and_grad(sharded_gdn, argnums=(0, 1, 2, 3, 4), has_aux=True))(*inputs)
    np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-4)
    for got, ref in zip(grads, ref_grads):
      np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-4)

  def _compare_with_single_device(self, ici, tokens, *, devices=None, atol=1e-4, rtol=1e-4, **overrides):
    """Loss and gradients of a model built on `ici` against the same weights on one device."""
    targets = jnp.roll(tokens, -1, axis=-1)
    segment_ids = jnp.ones(tokens.shape, dtype=jnp.int32).at[:, tokens.shape[1] // 2 :].set(2)

    def loss_fn(model):
      loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
          model, tokens, targets, segment_ids=segment_ids, router_aux_coeff=0.01
      )
      return loss

    mesh = create_mesh(ici=ici, devices=devices or self.devices)
    sharded = m3_models.create_model(_mini_config(**overrides), mesh, rngs=nnx.Rngs(0))
    with jax.set_mesh(mesh):
      loss_sharded, grads_sharded = _grads(loss_fn, sharded)
    single_mesh = create_mesh(devices=self.devices[:1])
    plain = m3_models.create_model(_mini_config(**overrides), single_mesh, rngs=nnx.Rngs(0))
    plain_params = _params(plain)
    for path, var in _params(sharded).items():
      plain_params[path].set_value(jnp.asarray(np.asarray(var[...])))
    with jax.set_mesh(single_mesh):
      loss_plain, grads_plain = _grads(loss_fn, plain)
    np.testing.assert_allclose(loss_sharded, loss_plain, rtol=1e-5, err_msg=str(ici))
    for name, grad in grads_sharded.items():
      np.testing.assert_allclose(grad, grads_plain[name], atol=atol, rtol=rtol, err_msg=f"{ici} {name}")

  def test_sequence_sharded_model_matches_single_device(self):
    """Sharding the sequence, over `context` or (EP = CP) over `expert`, moves bytes, not numbers.

    64 tokens are a whole number of 8-token Gated DeltaNet chunks per shard, so the recurrence takes the
    context-parallel rule; the mock asserts that it does.
    """
    tokens = jax.random.randint(jax.random.key(1), (4, 64), 4, 256, dtype=jnp.int32)
    rule = m3_kernels.context_parallel_chunk_gated_delta_rule
    for ici, overrides in (
        ({"context": -1}, {}),
        ({"expert": -1}, {"sharding_preset": "ep_as_cp"}),
        ({"fsdp": 2, "expert": 2}, {"sharding_preset": "ep_as_cp"}),
    ):
      with mock.patch.object(m3_kernels, "context_parallel_chunk_gated_delta_rule", wraps=rule) as cp:
        self._compare_with_single_device(ici, tokens, **overrides)
      self.assertEqual(cp.call_count, 3, f"{ici}: one call per Gated DeltaNet layer")
      length_axes = {call.kwargs["length_axes"] for call in cp.call_args_list}
      self.assertEqual(length_axes, {("context",) if "context" in ici else ("expert",)}, str(ici))

  def test_ragged_sequence_falls_back_to_the_unsharded_rule(self):
    """48 tokens over four shards are 12 each, not whole 8-token chunks: the recurrence gathers the sequence."""
    tokens = jax.random.randint(jax.random.key(1), (4, 48), 4, 256, dtype=jnp.int32)
    rule = m3_kernels.context_parallel_chunk_gated_delta_rule
    with mock.patch.object(m3_kernels, "context_parallel_chunk_gated_delta_rule", wraps=rule) as cp:
      self._compare_with_single_device({"context": -1}, tokens)
    self.assertEqual(cp.call_count, 0)

  def test_flash_attention_keeps_queries_on_their_sequence_shard(self):
    """The Splash kernel runs per sequence shard, with the kernel's block tables split like the queries."""
    tokens = jax.random.randint(jax.random.key(1), (2, 256), 4, 256, dtype=jnp.int32)
    splash, _ = m3_kernels.splash_modules()
    with mock.patch.object(splash, "make_splash_mha", wraps=splash.make_splash_mha) as make_kernel:
      # 256-token (32-chunk) GDN backward amplifies fp32 CP reduction-order
      # noise in `gdn_0` up to ~1.12e-4 identically under `flash` and `dense`
      # attention (`loss` matches <1e-6).
      self._compare_with_single_device(
          {"context": 2},
          tokens,
          devices=self.devices[:2],
          atol=3e-4,
          qsa_attention_kernel="flash",
          index_select_budget=256,
      )
    self.assertIn(2, [call.kwargs.get("q_seq_shards") for call in make_kernel.call_args_list])

  def test_moe_preserves_3d_sequence_sharding_and_logical_axis_rules(self):
    """Qwen3_8SparseMoeBlock passes 3D (B, S, D) tokens to routed_experts_fused with length=('context', 'expert')."""
    from maxtext.utils import sharding as maxtext_sharding  # pylint: disable=import-outside-toplevel

    cfg_default = _mini_config(sharding_preset="")
    cfg_epcp = _mini_config(sharding_preset="ep_as_cp")
    default_rules = {
        r[0]: tuple(r[1]) if isinstance(r[1], (list, tuple)) else r[1] for r in cfg_default.logical_axis_rules
    }
    epcp_rules = {r[0]: tuple(r[1]) if isinstance(r[1], (list, tuple)) else r[1] for r in cfg_epcp.logical_axis_rules}
    self.assertNotIn("expert", epcp_rules["activation_embed_and_logits_batch"])
    self.assertIn("expert", epcp_rules["activation_length"])
    epcp_synced_keys = frozenset(
        {
            "activation_embed_and_logits_batch",
            "activation_batch",
            "activation_batch_attn",
            "activation_kv_batch",
            "activation_batch_moe",
            "segment_ids_batch",
            "activation_prefill_kv_batch",
            "decode_batch",
            "activation_length",
            "activation_norm_length",
            "activation_norm_length_routed",
            "activation_length_attn",
            "activation_q_length",
            "activation_length_moe",
            "activation_norm_length_moe",
            "prefill_activation_length",
            "prefill_activation_norm_length",
        }
    )
    self.assertEqual(
        {k: v for k, v in epcp_rules.items() if k not in epcp_synced_keys},
        {k: v for k, v in default_rules.items() if k not in epcp_synced_keys},
    )
    probe_mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    self.assertEqual(maxtext_sharding.get_input_data_sharding(cfg_default, probe_mesh).spec, P(("fsdp", "expert"), None))
    self.assertEqual(maxtext_sharding.get_input_data_sharding(cfg_epcp, probe_mesh).spec, P("fsdp", "expert"))

    tokens = jax.random.randint(jax.random.key(1), (2, 32), 4, 256, dtype=jnp.int32)
    moe_mod = modeling_qwen3_8_flash_next.m3_moe
    with mock.patch.object(moe_mod, "routed_experts_fused", side_effect=lambda x, *a, **kw: x) as mocked_moe:
      mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
      model = m3_models.create_model(cfg_epcp, mesh, rngs=nnx.Rngs(0))
      with jax.set_mesh(mesh):
        out = model(tokens).logits
      self.assertEqual(out.shape, (2, 32, cfg_epcp.vocab_size))
    self.assertGreater(mocked_moe.call_count, 0)
    for call in mocked_moe.call_args_list:
      tok_arg = call.args[0]
      exec_cfg = call.kwargs["executor"]
      self.assertEqual(tok_arg.shape[:2], (2, 32))
      self.assertEqual(exec_cfg.length, ("context", "expert"))
      self.assertEqual(exec_cfg.batch, ("data", "fsdp", "fsdp_transpose"))

  def test_context_parallel_causal_conv1d_matches_unsharded(self):
    """Causal conv1d halo exchange (`ppermute` / `all_gather`) matches single-device `nnx.Conv(padding='CAUSAL')`."""
    b, s, c, k = 4, 32, 16, 4
    x = jax.random.normal(jax.random.key(0), (b, s, c), dtype=jnp.float32)
    kernel = jax.random.normal(jax.random.key(1), (k, 1, c), dtype=jnp.float32)
    cotangent = jax.random.normal(jax.random.key(2), (b, s, c), dtype=jnp.float32)

    def unsharded_fn(x_in, k_in):
      padded = jnp.pad(x_in, ((0, 0), (k - 1, 0), (0, 0)))
      out = jax.lax.conv_general_dilated(
          lhs=padded,
          rhs=k_in,
          window_strides=(1,),
          padding="VALID",
          dimension_numbers=("NWC", "WIO", "NWC"),
          feature_group_count=c,
      )
      return jnp.sum(out * cotangent), out

    (_, ref_out), (ref_dx, ref_dk) = jax.jit(jax.value_and_grad(unsharded_fn, argnums=(0, 1), has_aux=True))(x, kernel)

    for ici, batch_axes, length_axes, sharding in (
        ({"context": 4}, (), ("context",), DefaultSharding()),
        ({"fsdp": 2, "expert": 2}, ("fsdp",), ("expert",), EPasCP()),
        ({"context": 2, "expert": 2}, (), ("context", "expert"), EPasCP()),
    ):
      mesh = create_mesh(ici=ici, devices=self.devices)

      def sharded_fn(x_in, k_in, batch_axes=batch_axes, length_axes=length_axes, sharding=sharding):
        out = m3_kernels.context_parallel_causal_conv1d(
            x_in,
            k_in,
            batch_axes=batch_axes,
            length_axes=length_axes,
            sharding=sharding,
            dtype=jnp.float32,
        )
        return jnp.sum(out * cotangent), out

      with jax.set_mesh(mesh):
        (_, out), (dx, dk) = jax.jit(jax.value_and_grad(sharded_fn, argnums=(0, 1), has_aux=True))(x, kernel)
      np.testing.assert_allclose(out, ref_out, atol=1e-5, rtol=1e-5, err_msg=str(ici))
      np.testing.assert_allclose(dx, ref_dx, atol=1e-5, rtol=1e-5, err_msg=str(ici))
      np.testing.assert_allclose(dk, ref_dk, atol=1e-5, rtol=1e-5, err_msg=str(ici))

  def test_tpu7x_torus_yx_zcore_rings(self):
    """Verifies 1-hop tpu7x_torus_yx_zcore rings across (16, 8), (8, 16), and (4, 32) ICI shapes."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
    from maxtext.utils import maxtext_utils  # pylint: disable=import-outside-toplevel

    mock_devs = [
        SimpleNamespace(id=(x * 16 + y * 4 + z) * 2 + c, coords=(x, y, z), core_on_chip=c, slice_index=0)
        for x in range(4)
        for y in range(4)
        for z in range(4)
        for c in range(2)
    ]
    for fsdp_sz, ep_sz in ((16, 8), (8, 16), (4, 32)):
      ici_8d = [1, 1, fsdp_sz, 1, 1, 1, 1, ep_sz]
      dev_arr, stats = m3_sharding.build_tpu7x_torus_device_mesh(ici_8d, None, mock_devs)
      self.assertEqual(dev_arr.shape, tuple(ici_8d))
      self.assertEqual(stats["outer_diag_jumps"], 0)
      self.assertEqual(stats["inner_diag_jumps"], 0)
      self.assertLessEqual(stats["outer_max_hops"], 1)
      self.assertLessEqual(stats["inner_max_hops"], 1)
      self.assertEqual(len({d.id for d in dev_arr.ravel()}), 128)
      cfg_mock = SimpleNamespace(
          elastic_enabled=False,
          num_slices=1,
          subslice_shape="",
          enable_single_controller=False,
          inference_benchmark_test=False,
          ici_parallelism=list(ici_8d),
          dcn_parallelism=[1] * 8,
          allow_split_physical_axes=False,
          use_lineage=False,
          custom_mesh=m3_sharding.TPU7X_TORUS_YX_ZCORE,
          mesh_ring_axis="",
          optimize_mesh_for_tpu_v6e=False,
      )
      drv_arr = maxtext_utils.create_device_mesh(cfg_mock, devices=mock_devs)
      self.assertEqual([d.id for d in drv_arr.ravel()], [d.id for d in dev_arr.ravel()])

    # Devices without `core_on_chip` must still verify with zero false-positive diagonal jumps.
    mock_devs_no_core = [
        SimpleNamespace(id=(x * 16 + y * 4 + z) * 2 + c, coords=(x, y, z), slice_index=0)
        for x in range(4)
        for y in range(4)
        for z in range(4)
        for c in range(2)
    ]
    _, stats_no_core = m3_sharding.build_tpu7x_torus_device_mesh([1, 1, 16, 1, 1, 1, 1, 8], None, mock_devs_no_core)
    self.assertEqual(stats_no_core["outer_diag_jumps"], 0)
    self.assertEqual(stats_no_core["inner_diag_jumps"], 0)
    self.assertLessEqual(stats_no_core["outer_max_hops"], 1)
    self.assertLessEqual(stats_no_core["inner_max_hops"], 1)

    # Quantized 2D decoder projections trim 'expert' for 32-row FP8 alignment; unquantized weights keep full sharding.
    abs_mesh = jax.sharding.AbstractMesh((16, 8), ("fsdp", "expert"))
    shd = EPasCP()
    with (
        m3_sharding.enter_mesh_scope(abs_mesh),
        mock.patch.object(modeling_qwen3_8_flash_next.m3_kernels, "is_tpu_mesh", return_value=True),
    ):
      with modeling_qwen3_8_flash_next._align_embed_32_scope(SimpleNamespace(quantization="")):  # pylint: disable=protected-access
        bf16_meta = modeling_qwen3_8_flash_next._fp8_param_metadata(  # pylint: disable=protected-access
            shd, "q_proj", ("embed", "heads"), (2560, 6144)
        )
      self.assertEqual(bf16_meta["out_sharding"], P(("fsdp", "expert"), None))

      with modeling_qwen3_8_flash_next._align_embed_32_scope(  # pylint: disable=protected-access
          SimpleNamespace(quantization="fp8_full", quantize_router_proj=False)
      ):
        fp8_meta = modeling_qwen3_8_flash_next._fp8_param_metadata(  # pylint: disable=protected-access
            shd, "q_proj", ("embed", "heads"), (2560, 6144)
        )
      self.assertEqual(fp8_meta["out_sharding"], P("fsdp", None))

    # Model-level check: token_embedder, lm_head, skipped linear projections, and routers stay untrimmed.
    tiny_mesh = jax.sharding.AbstractMesh((2, 2), ("fsdp", "expert"))
    cfg_fp8 = _mini_config(quantization="fp8_full", quantize_router_proj=False, base_emb_dim=64)
    with (
        m3_sharding.enter_mesh_scope(tiny_mesh),
        mock.patch.object(modeling_qwen3_8_flash_next.m3_kernels, "is_tpu_mesh", return_value=True),
    ):
      abs_model = nnx.eval_shape(
          lambda: modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_fp8, sharding=shd, rngs=nnx.Rngs(0))
      )
    gdn0 = abs_model.decoder.first_cycle.gdn_0
    self.assertEqual(gdn0.linear_attn.in_proj_qkv.kernel.get_metadata()["out_sharding"], P("fsdp", None))
    self.assertEqual(
        abs_model.decoder.token_embedder.embedding.get_metadata()["out_sharding"], P(None, ("fsdp", "expert"))
    )
    self.assertEqual(abs_model.lm_head.kernel.get_metadata()["out_sharding"], P(("fsdp", "expert"), None))
    self.assertEqual(gdn0.linear_attn.in_proj_a.kernel.get_metadata()["out_sharding"], P(("fsdp", "expert"), None))
    self.assertEqual(gdn0.linear_attn.in_proj_b.kernel.get_metadata()["out_sharding"], P(("fsdp", "expert"), None))
    self.assertEqual(gdn0.mlp.gate.linear.kernel.get_metadata()["out_sharding"], P(("fsdp", "expert"), None))
    self.assertEqual(gdn0.mlp.shared_expert_gate.kernel.get_metadata()["out_sharding"], P(("fsdp", "expert"), None))
    self.assertEqual(
        gdn0.attn_hyper_connection.input_mix_weight_down.kernel.get_metadata()["out_sharding"],
        P(("fsdp", "expert"), None),
    )

    from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel

    cfg_no_qwix = _mini_config(quantization="fp8_full", use_qwix_quantization=False)
    with self.assertRaisesRegex(ValueError, "use_qwix_quantization=true"):
      model_creation_utils.create_model(cfg_no_qwix, create_mesh(devices=jax.devices()[:1]), rngs=nnx.Rngs(0))

  def test_get_input_data_sharding_respects_custom_mesh_and_rule_without_preset(self):
    """`use_m3_model=True` without `sharding_preset` must honor `custom_mesh_and_rule` logical_axis_rules."""
    import os  # pylint: disable=import-outside-toplevel
    from maxtext.utils import sharding as max_sharding  # pylint: disable=import-outside-toplevel

    cfg = pyconfig.initialize(
        [
            "",
            os.path.join(maxtext_globals.MAXTEXT_CONFIGS_DIR, "base.yml"),
            "model_name=qwen3.8-flash-next",
            "override_model_config=True",
            "use_m3_model=True",
            "custom_mesh_and_rule=ep-as-cp",
            "per_device_batch_size=0.5",
            "max_target_length=64",
            "ici_fsdp_parallelism=2",
            "ici_expert_parallelism=2",
            "dataset_type=synthetic",
            "enable_checkpointing=False",
        ]
    )
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices[:4])
    self.assertEqual(max_sharding.get_input_data_sharding(cfg, mesh).spec, P("fsdp", "expert"))

  @staticmethod
  def _make_engine_stub(mdl, model_name):
    """Builds a minimal engine stub verifying `configure_engine` hooks."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
    import optax  # pylint: disable=import-outside-toplevel

    class _EngineStub:
      """Minimal engine stub verifying configure_engine hooks."""

      def __init__(self):
        self._model = mdl
        self._config = SimpleNamespace(model_name=model_name)
        self._tx = optax.adamw(learning_rate=1e-3, weight_decay=0.1)
        self._optimizer = self._build_optimizer(self._tx)
        self.loss_fn = None
        self.has_aux = False
        self.gen_model_input_fn = "sentinel"

      def with_loss_fn(self, fn, has_aux=False):
        self.loss_fn = fn
        self.has_aux = has_aux
        return self

      def with_gen_model_input_fn(self, fn):
        self.gen_model_input_fn = fn
        return self

      def _build_optimizer(self, tx):
        return nnx.Optimizer(self._model, tx, wrt=nnx.Param)

    return _EngineStub()

  def test_configure_qwen3_8_engine_wires_loss_fn_with_mtp_and_router_aux(self):
    """`configure_qwen3_8_flash_next_engine` wires train/eval loss_fn, SFT router masking, and indexer freezing."""
    cfg = _mini_config(mtp_num_layers=1, load_balance_loss_weight=0.05, mtp_loss_scaling_factor=0.3)
    mesh = create_mesh(ici={"fsdp": 2}, devices=self.devices[:2])
    model = modeling_qwen3_8_flash_next.create_qwen3_8_flash_next_model(cfg, mesh=mesh, rngs=nnx.Rngs(params=0))

    stub = self._make_engine_stub(model, "qwen3.8-flash-next-mini")
    m3_models.configure_engine(stub)
    self.assertIsNotNone(stub.loss_fn)
    self.assertTrue(stub.has_aux)
    self.assertIsNone(stub.gen_model_input_fn)

    b, s = 2, 16
    batch = {
        "inputs": jnp.arange(b * s, dtype=jnp.int32).reshape(b, s) % cfg.vocab_size,
        "targets": (jnp.arange(b * s, dtype=jnp.int32).reshape(b, s) + 1) % cfg.vocab_size,
        "targets_segmentation": jnp.ones((b, s), dtype=jnp.int32),
        "inputs_segmentation": jnp.ones((b, s), dtype=jnp.int32),
        "inputs_position": jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)),
    }

    @nnx.jit
    def _train_step(m, opt, data):
      def _loss_only(mdl):
        metric, aux = stub.loss_fn(mdl, cfg, data, is_train=True)
        return metric.unreduced_sum / metric.denominator, aux

      (loss_val, aux), grads = nnx.value_and_grad(_loss_only, has_aux=True)(m)
      opt.update(m, grads)
      return loss_val, aux, grads

    @nnx.jit
    def _eval_step(m, data):
      return stub.loss_fn(m, cfg, data, is_train=False)

    indexer_before = {
        p: np.array(v)
        for p, v in jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param))
        if ".self_attn.indexer." in f".{jax.tree_util.keystr(p, simple=True, separator='.')}"
    }
    lm_head_before = np.array(model.lm_head.kernel[...])
    self.assertNotEmpty(indexer_before)

    with mesh:
      loss_val, aux, grads = _train_step(model, stub._optimizer, batch)  # pylint: disable=protected-access
      eval_metric, eval_aux = _eval_step(model, batch)
      # SFT prompt-only / zero-target batch must still route and compute router_loss over non-padding inputs.
      sft_batch = {
          **batch,
          "targets_segmentation": jnp.zeros((b, s), dtype=jnp.int32),
          "targets_loss_mask": jnp.zeros((b, s), dtype=jnp.int32),
      }
      sft_metric, sft_aux = _eval_step(model, sft_batch)

    self.assertTrue(np.isfinite(float(loss_val)))
    self.assertGreater(float(aux["moe_lb_loss"]), 0.0)
    self.assertGreater(float(aux["mtp_loss"]), 0.0)
    self.assertEqual(float(aux["total_weights"]), float(b * s))
    mtp_grads = [
        float(jnp.max(jnp.abs(v)))
        for p, v in jax.tree_util.tree_leaves_with_path(nnx.state(grads))
        if "mtp" in jax.tree_util.keystr(p)
    ]
    self.assertTrue(mtp_grads and max(mtp_grads) > 0.0)
    self.assertGreater(float(np.max(np.abs(np.array(model.lm_head.kernel[...]) - lm_head_before))), 0.0)
    for p, v in jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param)):
      if p in indexer_before:
        np.testing.assert_array_equal(np.array(v), indexer_before[p])

    # Eval mode (`is_train=False`) skips MTP computation and does not fold `mtp_loss` into reported eval loss.
    self.assertNotIn("mtp_loss", eval_aux)
    self.assertTrue(np.isfinite(float(eval_metric.unreduced_sum / eval_metric.denominator)))
    # SFT target masking does not zero out router load-balancing loss over valid input tokens.
    self.assertEqual(float(sft_metric.denominator), 0.0)
    self.assertEqual(float(sft_metric.unreduced_sum), 0.0)
    self.assertGreater(float(sft_aux["moe_lb_loss"]), 0.0)

  def test_configure_qwen3_8_engine_preserves_skip_step_on_spikes_outermost(self):
    """`configure_qwen3_8_flash_next_engine` keeps `skip_step_on_spikes` outermost so `is_skipped` stays top-level."""
    from maxtext.optimizers import optimizers  # pylint: disable=import-outside-toplevel

    cfg = _mini_config(
        mtp_num_layers=0,
        skip_step_on_spikes=True,
        skip_step_interval=4,
        skip_step_scaling_factor=3.0,
        adam_weight_decay=0.1,
    )
    mesh = create_mesh(ici={"fsdp": 2}, devices=self.devices[:2])
    model = modeling_qwen3_8_flash_next.create_qwen3_8_flash_next_model(cfg, mesh=mesh, rngs=nnx.Rngs(params=0))

    def _lr_schedule(_step):
      return jnp.asarray(1e-3, dtype=jnp.float32)

    class _SpikesEngineStub:
      """Engine stub mirroring MaxTextTrainingEngine attributes when `skip_step_on_spikes=True`."""

      def __init__(self):
        self._model = model
        self._config = cfg
        self._mesh = mesh
        self._learning_rate_schedule = _lr_schedule
        self._tx = optimizers.get_optimizer(cfg, _lr_schedule, model, mesh=mesh)
        self._optimizer = self._build_optimizer(self._tx)
        self.loss_fn = None
        self.has_aux = False
        self.gen_model_input_fn = "sentinel"

      def with_loss_fn(self, fn, has_aux=False):
        self.loss_fn = fn
        self.has_aux = has_aux
        return self

      def with_gen_model_input_fn(self, fn):
        self.gen_model_input_fn = fn
        return self

      def _build_optimizer(self, tx):
        return nnx.Optimizer(self._model, tx, wrt=nnx.Param)

    stub = _SpikesEngineStub()
    m3_models.configure_engine(stub)
    opt_state = nnx.to_pure_dict(nnx.state(stub._optimizer))["opt_state"]  # pylint: disable=protected-access
    self.assertIsInstance(opt_state, dict)
    self.assertIn("is_skipped", opt_state)

  def test_configure_qwen4_engine_wires_loss_fn_and_freezes_indexer(self):
    """`configure_engine` dispatches `qwen4-35b-a3b` to `configure_qwen3_8_flash_next_engine`."""
    self.assertIs(
        m3_models.MODEL_ENGINE_CONFIG_REGISTRY["qwen4-35b-a3b"],
        m3_models.configure_qwen3_8_flash_next_engine,
    )
    cfg = m3_test_utils.tiny_config(
        "qwen4-35b-a3b",
        load_balance_loss_weight=0.05,
        scan_layers=True,
        remat_policy="none",
        packing=False,
        dtype="float32",
        weight_dtype="float32",
        context_parallel_load_balance=False,
        run_name="qwen4_engine_test",
    )
    self.assertEqual(cfg.mtp_num_layers, 0)
    mesh = create_mesh(devices=self.devices[:1])
    model = modeling_qwen3_8_flash_next.create_qwen3_8_flash_next_model(cfg, mesh=mesh, rngs=nnx.Rngs(params=0))
    self.assertIsNone(model.mtp)

    stub = self._make_engine_stub(model, "qwen4-35b-a3b")
    m3_models.configure_engine(stub)
    self.assertIs(stub.loss_fn, m3_models.qwen3_8_engine_loss_fn)
    self.assertTrue(stub.has_aux)
    self.assertIsNone(stub.gen_model_input_fn)

    b, s = 1, 8
    batch = {
        "inputs": jnp.arange(b * s, dtype=jnp.int32).reshape(b, s) % cfg.vocab_size,
        "targets": (jnp.arange(b * s, dtype=jnp.int32).reshape(b, s) + 1) % cfg.vocab_size,
        "targets_segmentation": jnp.ones((b, s), dtype=jnp.int32),
        "inputs_segmentation": jnp.ones((b, s), dtype=jnp.int32),
        "inputs_position": jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)),
    }

    @nnx.jit
    def _loss_step(m, data):
      return stub.loss_fn(m, cfg, data, is_train=True)

    @nnx.jit
    def _opt_step(m, opt, grads):
      opt.update(m, grads)

    indexer_before = {
        p: np.array(v)
        for p, v in jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param))
        if ".self_attn.indexer." in f".{jax.tree_util.keystr(p, simple=True, separator='.')}"
    }
    lm_head_before = np.array(model.lm_head.kernel[...])
    self.assertNotEmpty(indexer_before)

    with mesh:
      metric, aux = _loss_step(model, batch)
      unit_grads = jax.tree_util.tree_map(jnp.ones_like, nnx.state(model, nnx.Param))
      _opt_step(model, stub._optimizer, unit_grads)  # pylint: disable=protected-access

    self.assertTrue(np.isfinite(float(metric.unreduced_sum / metric.denominator)))
    self.assertGreater(float(aux["moe_lb_loss"]), 0.0)
    self.assertNotIn("mtp_loss", aux)
    self.assertGreater(float(np.max(np.abs(np.array(model.lm_head.kernel[...]) - lm_head_before))), 0.0)
    for p, v in jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param)):
      if p in indexer_before:
        np.testing.assert_array_equal(np.array(v), indexer_before[p])

  def test_rl_config_ep_as_cp_rewrites_logical_axis_rules(self):
    """`RLConfig` rewrites `logical_axis_rules` and matching `logical_axis_rules_for_eval` for `ep_as_cp`."""
    from maxtext.configs import types as config_types  # pylint: disable=import-outside-toplevel

    cfg = config_types.RLConfig(
        model_name="qwen3.8-flash-next-mini",
        tokenizer_path="dummy",
        use_m3_model=True,
        sharding_preset="ep_as_cp",
        logical_axis_rules_for_eval=[
            ["activation_batch", ["data", "fsdp", "expert"]],
            ["activation_length", ["context"]],
        ],
    )
    rules_map = {rule[0]: list(rule[1]) for rule in cfg.logical_axis_rules}
    self.assertNotIn("expert", rules_map["activation_batch"])
    self.assertNotIn("expert", rules_map["activation_embed_and_logits_batch"])
    self.assertIn("expert", rules_map["activation_length"])
    self.assertIn("expert", rules_map["activation_norm_length"])
    eval_rules_map = {rule[0]: list(rule[1]) for rule in cfg.logical_axis_rules_for_eval}
    self.assertNotIn("expert", eval_rules_map["activation_batch"])
    self.assertIn("expert", eval_rules_map["activation_length"])

    with self.assertRaisesRegex(ValueError, "qwen4-35b-a3b requires use_m3_model=True"):
      config_types.RLConfig(model_name="qwen4-35b-a3b", tokenizer_path="dummy", use_m3_model=False)

  def test_checkpoint_names_emitted_and_gdn_context_tag(self):
    """Both GDN and QSA sublayers emit savepoint tags including `moe_disp_ep_qtr`/`moe_disp_ep_half`."""
    cfg = _mini_config(scan_layers=True, base_num_decoder_layers=8)
    mesh = create_mesh(devices=jax.devices()[:1])
    tokens = jnp.ones((1, 8), dtype=jnp.int32)
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      emitted = m3_remat.checkpoint_names(model, tokens)
      expected = frozenset(
          {
              "decoder_layer_input",
              "hidden_states",
              "self_attn",
              "moe_routing",
              "moe_disp_ep",
              "moe_disp_ep_half",
              "moe_disp_ep_qtr",
              "moe_gate_up",
              "moe_routed_slots",
              "moe_routed_output",
              "qkv_proj",
              "query_proj",
              "key_proj",
              "value_proj",
              "context",
              "out_proj",
              "mlpwi_0",
              "mlpwi_1",
              "mlpwo",
          }
      )
      self.assertEqual(emitted - {"qsa_packed_mask", "qsa_local_pos"}, expected)
      gdn_emitted = m3_remat.checkpoint_names(
          model.decoder.first_cycle.gdn_0.linear_attn,
          jnp.ones((1, 8, cfg.emb_dim), dtype=jnp.float32),
      )
      self.assertEqual(gdn_emitted, frozenset({"qkv_proj", "context", "out_proj"}))
      # Verify selective-layer tags on individual cycle sublayers (`0 -> qtr+half`, `2 -> half`, `1,3 -> base`).
      x_sub = jnp.ones((1, 8, cfg.emb_dim * cfg.hc_count), dtype=jnp.float32)
      self.assertIn("moe_disp_ep_qtr", m3_remat.checkpoint_names(model.decoder.first_cycle.gdn_0, x_sub))
      self.assertNotIn("moe_disp_ep_half", m3_remat.checkpoint_names(model.decoder.first_cycle.gdn_1, x_sub))
      self.assertIn("moe_disp_ep_half", m3_remat.checkpoint_names(model.decoder.first_cycle.gdn_2, x_sub))
      self.assertNotIn("moe_disp_ep_qtr", m3_remat.checkpoint_names(model.decoder.first_cycle.gdn_2, x_sub))
      self.assertNotIn("moe_disp_ep_half", m3_remat.checkpoint_names(model.decoder.first_cycle.qsa_3, x_sub))

  def test_check_tags_all_remat_policies(self):
    """`m3.infra.remat.check_tags` succeeds for every policy in `REMAT_POLICIES` and preserves explicit lists."""
    cfg = _mini_config(scan_layers=True, base_num_decoder_layers=8)
    mesh = create_mesh(devices=jax.devices()[:1])
    tokens = jnp.ones((1, 8), dtype=jnp.int32)
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      for policy_name in m3_remat.REMAT_POLICIES:
        policy_cfg = _mini_config(
            scan_layers=True,
            base_num_decoder_layers=8,
            remat_policy=policy_name,
            tensors_on_device=["qkv_proj", "moe_disp_ep_qtr"] if policy_name == "custom" else None,
            tensors_to_offload=["hidden_states"] if policy_name == "custom" else None,
        )
        if policy_name == "custom":
          self.assertEqual(list(policy_cfg.tensors_on_device), ["qkv_proj", "moe_disp_ep_qtr"])
          self.assertEqual(list(policy_cfg.tensors_to_offload), ["hidden_states"])
        found = m3_remat.check_tags(model, policy_cfg, tokens)
        resolved = m3_remat.resolve_policy(policy_cfg)
        if resolved is not None and resolved.names is not None:
          self.assertTrue(bool(found & set(resolved.names)), msg=f"No matching tags for {policy_name}")

  def test_remat_policies_grad_parity_and_param_path_invariance(self):
    """Remat policies preserve `nnx.Param` paths and match `remat_policy='none'` loss and gradients on a 4-device mesh."""
    # `fsdp=2, expert=2` shards batch across all 4 CPU devices (avoiding JAX 0.11.1's CPU SPMD
    # replicated-axis depthwise conv backward bug; see `test_sharded_model_matches_single_device`)
    # and exercises real EP `shard_map` `moe_disp_ep_qtr` savepoints.
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    tokens = jnp.arange(32, dtype=jnp.int32).reshape((4, 8)) % 64
    targets = jnp.roll(tokens, shift=-1, axis=-1)

    with jax.set_mesh(mesh):
      base_cfg = _mini_config(
          scan_layers=True, base_num_decoder_layers=8, use_ple_layer=False, mtp_num_layers=0, remat_policy="none"
      )
      base_model = m3_models.create_model(base_cfg, mesh, rngs=nnx.Rngs(0))
      base_param_sig = [(k, v.shape, v.dtype) for k, v in _params(base_model).items()]
      base_state = nnx.state(base_model)

      def _loss_fn(mod):
        loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
            mod, tokens, targets, router_aux_coeff=0.01, use_mtp=False
        )
        return loss

      ref_loss, ref_grads = _grads(_loss_fn, base_model)
      cases = [
          ("full", None, None),
          ("custom", ["hidden_states", "self_attn", "moe_routed_output", "moe_disp_ep_qtr"], []),
      ]
      if jax.default_backend() == "tpu":
        cases.extend(
            [
                ("hidden_state_with_offload", None, None),
                ("custom", ["qkv_proj"], ["hidden_states"]),
            ]
        )

      for pol, saved, offloaded in cases:
        label = f"{pol}:{saved}:{offloaded}"
        cfg_p = _mini_config(
            scan_layers=True,
            base_num_decoder_layers=8,
            use_ple_layer=False,
            mtp_num_layers=0,
            remat_policy=pol,
            tensors_on_device=saved,
            tensors_to_offload=offloaded,
        )
        m_p = m3_models.create_model(cfg_p, mesh, rngs=nnx.Rngs(1))
        nnx.update(m_p, base_state)
        m3_remat.maybe_apply_remat(m_p, cfg_p, model_mode="train")
        self.assertTrue(m_p.decoder.remat)
        self.assertEqual([(k, v.shape, v.dtype) for k, v in _params(m_p).items()], base_param_sig)
        loss_p, grads_p = _grads(_loss_fn, m_p)
        np.testing.assert_allclose(loss_p, ref_loss, atol=1e-4, rtol=1e-4, err_msg=label)
        for name, ref_g in ref_grads.items():
          np.testing.assert_allclose(grads_p[name], ref_g, atol=1e-4, rtol=1e-4, err_msg=f"{label}:{name}")

  def test_ep_as_cp_remat_exercises_cp_gdn_and_conv1d_context_tags(self):
    """Verifies 4-device `ep_as_cp` emits CP `context` tags (`state_in`, `left_halo`) and matches grad parity."""
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    # 32 tokens across expert=2 -> 16 local tokens = 1 full 16-token GDN chunk and >= conv_kernel - 1.
    tokens = jnp.arange(64, dtype=jnp.int32).reshape((2, 32)) % 64
    targets = jnp.roll(tokens, shift=-1, axis=-1)
    common = {
        "scan_layers": True,
        "base_num_decoder_layers": 8,
        "use_ple_layer": False,
        "mtp_num_layers": 0,
        "sharding_preset": "ep_as_cp",
        "gdn_chunk_size": 16,
    }
    with jax.set_mesh(mesh):
      base_cfg = _mini_config(remat_policy="none", **common)
      base_model = m3_models.create_model(base_cfg, mesh, rngs=nnx.Rngs(0))
      base_state = nnx.state(base_model)
      cfg_remat = _mini_config(remat_policy="custom", tensors_on_device=["context"], **common)
      self.assertEqual(list(cfg_remat.tensors_on_device), ["context"])
      self.assertEqual(list(cfg_remat.tensors_to_offload), [])
      remat_model = m3_models.create_model(cfg_remat, mesh, rngs=nnx.Rngs(1))
      nnx.update(remat_model, base_state)
      m3_remat.maybe_apply_remat(remat_model, cfg_remat, model_mode="train")

      def _loss_fn(mod):
        loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
            mod, tokens, targets, router_aux_coeff=0.01, use_mtp=False
        )
        return loss

      with (
          mock.patch.object(
              m3_kernels,
              "context_parallel_chunk_gated_delta_rule",
              wraps=m3_kernels.context_parallel_chunk_gated_delta_rule,
          ) as cp_gdn,
          mock.patch.object(
              m3_kernels,
              "context_parallel_causal_conv1d",
              wraps=m3_kernels.context_parallel_causal_conv1d,
          ) as cp_conv,
      ):
        ref_loss, ref_grads = _grads(_loss_fn, base_model)
        got_loss, got_grads = _grads(_loss_fn, remat_model)
      self.assertGreater(cp_gdn.call_count, 0)
      self.assertGreater(cp_conv.call_count, 0)
      np.testing.assert_allclose(got_loss, ref_loss, atol=1e-4, rtol=1e-4)
      for name, ref_g in ref_grads.items():
        np.testing.assert_allclose(got_grads[name], ref_g, atol=1e-4, rtol=1e-4, err_msg=name)

  def test_custom_remat_explicit_lists_via_pyconfig(self):
    """Validates `tensors_to_offload`-only default, overlap rejection, mixed-flag rejection, and round-trips."""
    base_argv = [
        "train.py",
        f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml",
        "run_name=test_custom_remat",
        "remat_policy=custom",
    ]
    cfg_off_only = pyconfig.initialize([*base_argv, "tensors_to_offload=['decoder_layer_input']"])
    self.assertEqual(list(cfg_off_only.tensors_on_device), [])
    self.assertEqual(list(cfg_off_only.tensors_to_offload), ["decoder_layer_input"])

    cfg_sa_ctx = pyconfig.initialize([*base_argv, "qkv_proj=offload", "sa_context_offload_fp8=True"])
    self.assertIn("context_offload", cfg_sa_ctx.tensors_to_offload)
    pydantic_cfg = cfg_sa_ctx._pydantic_config  # pylint: disable=protected-access
    cfg_sa_ctx_rt = type(pydantic_cfg)(**pydantic_cfg.model_dump())
    self.assertEqual(list(cfg_sa_ctx_rt.tensors_on_device), list(cfg_sa_ctx.tensors_on_device))
    self.assertEqual(list(cfg_sa_ctx_rt.tensors_to_offload), list(cfg_sa_ctx.tensors_to_offload))

    with self.assertRaisesRegex(ValueError, "both tensors_on_device and tensors_to_offload"):
      pyconfig.initialize([*base_argv, "tensors_on_device=['qkv_proj']", "tensors_to_offload=['qkv_proj']"])

    with self.assertRaisesRegex(ValueError, "Cannot mix explicit"):
      pyconfig.initialize([*base_argv, "tensors_to_offload=['hidden_states']", "qkv_proj=device"])


if __name__ == "__main__":
  absltest.main()
