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

"""Tests for the MPMD pipeline's model (models.py) on CPU devices.

These run the MPMD-only code paths (pre-gather, deferred expert-gradient reduce-scatter) without ``mpmd.jit``, so they
need neither Shardy MPMD nor Pathways.
"""

import contextlib
import dataclasses
import gc
import re
import sys
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from maxtext.common.common_types import DecoderBlockType
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.utils import model_creation_utils

from maxtext.experimental.mpmd.partir import batch_split
from maxtext.experimental.mpmd.partir import config as config_lib
from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import mesh_utils
from maxtext.experimental.mpmd.partir import models
from maxtext.experimental.mpmd.partir import train_step as ts


def IDENTITY(name):  # pylint: disable=invalid-name
  """A stage wrapper that leaves the stage as it is: the MPMD-only code paths, without mpmd.jit."""
  del name
  return lambda fn: fn


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


def jax_own_sharding_constraint():
  """Puts JAX's own jax.lax.with_sharding_constraint back in place while the context is entered.

  maxtext.integration.tunix.tunix_adapter, which model_creation_utils imports (so does every pytest process that
  collects this file), replaces it process-wide with one that reshards wherever the constraint fails. Under Explicit
  axes, where a sharding constraint only asserts, that would hide a constraint the port uses where it must reshard; the
  port itself never imports the adapter.
  """
  adapter = sys.modules.get("maxtext.integration.tunix.tunix_adapter")
  jax_own = getattr(adapter, "_orig_wsc", jax.lax.with_sharding_constraint)  # what the adapter replaced
  return mock.patch.object(jax.lax, "with_sharding_constraint", jax_own)


def rel_l2(mine, theirs):
  mine, theirs = np.asarray(mine, np.float64), np.asarray(theirs, np.float64)
  return np.linalg.norm(mine - theirs) / max(np.linalg.norm(theirs), 1e-30)


def batch_of(rows, seq_len, vocab_size, seed=0):
  """A synthetic batch: random tokens, targets shifted by one, no padding."""
  tokens = np.random.default_rng(seed).integers(0, vocab_size, size=(rows, seq_len + 1), dtype=np.int32)
  positions = np.tile(np.arange(seq_len + 1, dtype=np.int32), (rows, 1))
  segmentation = np.ones((rows, seq_len), dtype=np.int32)
  return {
      "inputs": tokens[:, :-1],
      "inputs_position": positions[:, :-1],
      "inputs_segmentation": segmentation,
      "targets": tokens[:, 1:],
      "targets_position": positions[:, 1:],
      "targets_segmentation": segmentation,
  }


def build(hparams, devices, unit_shard_fn=None):
  """The MaxText config, stage topology, graphdef and parameters `runner.build` would make for the MPMD step, without
  Shardy: under --shard_mode=explicit built under the logical axis rules the step runs the layers under
  (models.build_context)."""
  cfg = config_lib.build_maxtext_config(hparams)
  topology = mesh_utils.create_stage_meshes(
      devices,
      hparams.num_stages,
      hparams.fsdp,
      hparams.expert,
      batch_split=hparams.batch_split,
      explicit=hparams.shard_mode == "explicit",
  )
  microbatch_rows = int(cfg.per_device_batch_size * topology.devices_per_stage) // hparams.num_microbatches
  with models.build_context(cfg, topology.meshes["m0"], microbatch_rows):
    graphdef, params = models.PipelinedTransformer.init_split(
        config=cfg,
        mesh=topology.meshes["m0"],
        rngs=nnx.Rngs(hparams.seed),
        unit_shard_fn=unit_shard_fn,
        remat_policy=hparams.mpmd_remat_policy,
        stage_layer_counts=hparams.stage_layer_counts,
    )
  return cfg, topology, graphdef, params


def abstract_build(hparams, devices):
  """The graphdef and shape-only parameters (with their logical axes) `build` would make, without initialising any."""
  cfg = config_lib.build_maxtext_config(hparams)
  mesh = mesh_utils.create_stage_meshes(devices, hparams.num_stages, hparams.fsdp, hparams.expert).meshes["m0"]
  model = nnx.eval_shape(
      lambda: models.PipelinedTransformer(
          cfg,
          mesh,
          rngs=nnx.Rngs(hparams.seed),
          remat_policy=hparams.mpmd_remat_policy,
          stage_layer_counts=hparams.stage_layer_counts,
      )
  )
  return model.split()


def deepseek3_tiny(**kw):
  return hp.Hparams(
      model_name="deepseek3-tiny",
      max_target_length=16,
      emb_dim=128,
      mlp_dim=256,
      vocab_size=512,
      first_num_dense_layers=1,
      maxtext_overrides=("dtype=float32",),
      **kw,
  )


def deepseek3_tiny_batch_split(**kw):
  """deepseek3-tiny under --batch_split, on one stage of data=1 x fsdp=2 x expert=2 CPU devices (the 4 MaxText's CPU
  tests run with): layer0 dense, layer1-3 MoE.

  Its YAML leaves off the node-limited routing MaxText's batch-split layer always computes (batch_split.check_config),
  hence the routing groups.
  """
  return hp.Hparams(
      model_name="deepseek3-tiny",
      num_layers=4,
      num_stages=1,
      fsdp=2,
      expert=2,
      max_target_length=16,
      emb_dim=128,
      mlp_dim=256,
      vocab_size=512,
      first_num_dense_layers=1,
      per_device_batch_size=4.0,
      num_microbatches=2,
      maxtext_overrides=("n_routing_groups=4", "topk_routing_group=2"),
      batch_split=True,
      **kw,
  )


# A model of each supported decoder block (hparams.SUPPORTED_DECODER_BLOCKS).
MODELS_BY_BLOCK = {
    "simple_mlp": "simple",
    "deepseek": "deepseek3-tiny",
    "llama2": "llama3.1-8b",
    "mistral": "mistral-7b",
    "mixtral": "mixtral-8x7b",
    "qwen3": "qwen3-8b",
    "qwen3_moe": "qwen3-30b-a3b",
}


class SupportedBlocksTest(unittest.TestCase):
  """Every supported decoder block builds through MaxText's private NNXDecoder helpers and runs forward."""

  def check_blocks(self, blocks):
    """Each of `blocks` (MODELS_BY_BLOCK's keys) builds a 2-layer model that runs forward to finite logits."""
    devices = cpu_devices(1)
    small = {"num_layers": 2, "num_stages": 1, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128, "vocab_size": 128}
    self.assertEqual(set(MODELS_BY_BLOCK), set(hp.SUPPORTED_DECODER_BLOCKS))
    for block in blocks:
      model_name = MODELS_BY_BLOCK[block]
      with self.subTest(block=block):
        h = hp.Hparams(model_name=model_name, **small)
        cfg, _, graphdef, params = build(h, devices)
        self.assertEqual(cfg.decoder_block.value, block)
        self.assertEqual(graphdef.num_layers, 2)
        batch = batch_of(2, 8, 128)
        logits = jax.jit(lambda p, b, g=graphdef: models.forward(g, p, b, wrap=models.UNWRAPPED))(params, batch)
        self.assertEqual(logits.shape, (2, 8, 128))
        self.assertTrue(bool(jnp.isfinite(logits).all()))

  def test_simple_mlp_builds_and_runs(self):
    """simple_mlp, which MaxTextTransformerTest leaves out; the blocks it compares build and run there."""
    self.check_blocks(["simple_mlp"])

  @pytest.mark.scheduled_only  # every PR: test_simple_mlp_builds_and_runs and MaxTextTransformerTest's two blocks
  def test_every_supported_block_builds_and_runs(self):
    self.check_blocks(list(MODELS_BY_BLOCK))

  def test_refuses_an_unsupported_block_at_build_time(self):
    cfg = config_lib.build_maxtext_config(hp.Hparams(model_name="simple", num_layers=2, num_stages=1))
    with self.assertRaisesRegex(ValueError, "Unsupported decoder_block"):
      models.PipelinedTransformer(
          cfg.replace(decoder_block=DecoderBlockType.GPT3),
          Mesh(np.asarray(cpu_devices(1)), ("fsdp",)),
          rngs=nnx.Rngs(0),
          remat_policy="none",
          stage_layer_counts=(),
      )


class MaxTextTransformerTest(unittest.TestCase):
  """The model computes MaxText's: from the parameters of MaxText's own (unscanned) NNX Transformer, the same logits.

  Parity compares MPMD against this same model unpipelined, so it cannot see the model drift from MaxText's. The
  output head once had no final norm (llama3.1-8b's first loss 24.8, MaxText's 12.3). simple_mlp is left out: MaxText's
  own unscanned NNX decoder returns logits of shape [vocab] for it.
  """

  SMALL = {"num_layers": 2, "num_stages": 1, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128, "vocab_size": 128}

  def assert_logits_match(self, hparams):
    """Builds both models, copies MaxText's parameters into the per-unit dict, and compares float32 logits."""
    devices = cpu_devices(1)
    cfg, _, graphdef, params = build(hparams, devices)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      reference = model_creation_utils.from_config(cfg, devices=devices, rngs=nnx.Rngs(1))
    reference_def, reference_state = nnx.split(reference)
    leaves = {
        jax.tree_util.keystr(path): leaf
        for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(reference, nnx.Param))[0]
    }
    decoder = nnx.state(reference, nnx.Param)["decoder"]

    def index(prefix):
      return [key for _, key in sorted((int(k[len(prefix) :]), k) for k in decoder if re.fullmatch(prefix + r"\d+", k))]

    # MaxText's decoder layers from input to output (DeepSeek: its dense layers, then its MoE layers).
    layer_keys = index("dense_layers_") + index("moe_layers_") + index("layers_")
    self.assertEqual(len(layer_keys), graphdef.num_layers)

    def maxtext_path(path):
      unit, rest = re.fullmatch(r"\['(\w+)'\](.*)", path).groups()
      if unit == mesh_utils.EMBED_NAME:
        return "['token_embedder']" + rest
      if unit == mesh_utils.UNEMBED_NAME:  # decoder_norm and logits_dense
        return "['decoder']" + rest
      return f"['decoder']['{layer_keys[int(unit[len('layer'):])]}']" + rest

    flat, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [maxtext_path(jax.tree_util.keystr(path)) for path, _ in flat]
    self.assertEqual(sorted(paths), sorted(leaves))  # every parameter of MaxText's model, each once
    for (_, leaf), path in zip(flat, paths):
      self.assertEqual(leaf.shape, leaves[path].shape, path)
    params = jax.tree_util.tree_unflatten(treedef, [leaves[path] for path in paths])

    batch = batch_of(2, hparams.max_target_length, hparams.vocab_size)
    mine = jax.jit(lambda p, b: models.forward(graphdef, p, b, wrap=models.UNWRAPPED))(params, batch)

    def run_reference(state, b):
      logits = nnx.merge(reference_def, state)(
          b["inputs"],
          b["inputs_position"],
          decoder_segment_ids=b["inputs_segmentation"],
          enable_dropout=False,
          model_mode=MODEL_MODE_TRAIN,
      )
      return logits[0] if isinstance(logits, tuple) else logits

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      theirs = jax.jit(run_reference)(reference_state, batch)
    self.assertEqual(mine.shape, theirs.shape)
    self.assertLess(rel_l2(mine, theirs), 1e-5)

  FLOAT32 = ("dtype=float32", "weight_dtype=float32", "matmul_precision=highest")

  def check_blocks(self, blocks):
    """Each of `blocks`, in float32, against MaxText's Transformer (DeepSeek with its first layer dense)."""
    for block in blocks:
      with self.subTest(block=block):
        dense = {"first_num_dense_layers": 1} if block == "deepseek" else {}
        self.assert_logits_match(
            hp.Hparams(model_name=MODELS_BY_BLOCK[block], maxtext_overrides=self.FLOAT32, **dense, **self.SMALL)
        )

  def test_same_logits_for_a_dense_and_an_moe_block(self):
    """llama2 (the output head that had no final norm) and deepseek (MLA, a dense layer, then MoE layers)."""
    self.check_blocks(["llama2", "deepseek"])

  @pytest.mark.scheduled_only  # every PR: test_same_logits_for_a_dense_and_an_moe_block
  def test_same_logits_as_maxtexts_transformer(self):
    float32 = self.FLOAT32
    self.check_blocks([block for block in MODELS_BY_BLOCK if block != "simple_mlp"])
    with self.subTest(block="deepseek with hyper-connections"):
      self.assert_logits_match(
          hp.Hparams(
              model_name="deepseek3-tiny",
              first_num_dense_layers=1,
              maxtext_overrides=(*float32, "mhc_expansion_rate=4"),
              **self.SMALL,
          )
      )


# The classes that run on every PR alone share one CI worker (xdist_group): a worker that enters another test module
# clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.  The classes
# with scheduled tests are left to spread over the workers, so that a scheduled run does not serialize them.
@pytest.mark.xdist_group(name="models_test.every_pr")
class ModelSettingsTest(unittest.TestCase):
  """The MPMD-only settings travel with the model, not as extra keys of MaxText's config."""

  def test_graphdef_carries_the_remat_policy_and_stage_layer_counts(self):
    h = hp.Hparams(
        model_name="simple",
        num_layers=4,
        num_stages=2,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=128,
        max_target_length=8,
        remat=True,
        remat_policy="minimal",
        stage_layer_counts=(1, 3),
    )
    cfg, _, graphdef, params = build(h, cpu_devices(2))
    self.assertEqual((graphdef.remat_policy, graphdef.stage_layer_counts), ("minimal", (1, 3)))
    self.assertEqual(
        models._unit_stages(graphdef, params),  # pylint: disable=protected-access
        [("embed", 0), ("layer0", 0), ("layer1", 1), ("layer2", 1), ("layer3", 1), ("unembed", 1)],
    )
    # Required: a caller that forgot them would silently lose remat or uneven stages.
    with self.assertRaisesRegex(TypeError, "missing 2 required keyword-only arguments: 'remat_policy' and"):
      models.PipelinedTransformer.init_split(cfg, graphdef.mesh, rngs=nnx.Rngs(0))  # pylint: disable=missing-kwoa
    fields = {f.name: getattr(graphdef, f.name) for f in dataclasses.fields(graphdef) if f.name != "remat_policy"}
    with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'remat_policy'"):
      models.PipelineGraphDef(**fields)
    # A copy of MaxText's config (replace() rebuilds it from its typed fields) still describes the same model.
    self.assertEqual(cfg.replace(learning_rate=0.5).remat_policy, cfg.remat_policy)


def checkpoint_policies(jaxpr):
  """The policy of every jax.checkpoint in `jaxpr` and the jaxprs it calls, in order (None: save nothing)."""
  found = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name in ("checkpoint", "remat2"):
      found.append(eqn.params["policy"])
    for value in eqn.params.values():
      inner = getattr(value, "jaxpr", value)
      if hasattr(inner, "eqns"):
        found += checkpoint_policies(inner)
  return found


@pytest.mark.xdist_group(name="models_test.every_pr")
class RematPolicyTest(unittest.TestCase):
  """Each layer is checkpointed with the policy MaxText's own resolver (NNXDecoder.get_remat_policy) gives the name."""

  def test_maxtexts_resolver_takes_every_policy(self):
    """hparams.REMAT_POLICIES is a literal: each must be a name MaxText's resolver (and so its trainer) accepts."""
    cfg = config_lib.build_maxtext_config(hp.Hparams(model_name="simple", num_layers=2, num_stages=1))
    for policy in hp.REMAT_POLICIES:
      enabled, jax_policy = models._resolve_remat_policy(cfg, policy)  # pylint: disable=protected-access
      self.assertEqual((enabled, jax_policy is None), (True, policy == "full"), policy)
    self.assertEqual(models._resolve_remat_policy(cfg, "none"), (False, None))  # pylint: disable=protected-access

  def test_every_layer_is_checkpointed_with_it(self):
    devices = cpu_devices(1)
    small = {"num_layers": 3, "num_stages": 1, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128, "vocab_size": 128}
    for remat, policy in ((False, "full"), (True, "full"), (True, "save_dot_except_mlp")):
      _, _, graphdef, params = build(hp.Hparams(model_name="simple", remat=remat, remat_policy=policy, **small), devices)
      jaxpr = jax.make_jaxpr(lambda p, b, g=graphdef: models.forward(g, p, b, wrap=models.UNWRAPPED))(
          params, batch_of(2, 8, 128)
      )
      found = checkpoint_policies(jaxpr.jaxpr)
      if not remat:
        self.assertEqual(found, [])
        continue
      # The embedding, then each of the 3 layers with the policy.
      self.assertEqual([p is None for p in found], [True] + [policy == "full"] * 3, policy)


@pytest.mark.xdist_group(name="models_test.every_pr")
class HyperConnectionsTest(unittest.TestCase):
  """DeepSeek's mHC streams, expanded after the embedding and summed before the output head as MaxText's decoder does."""

  SMALL = {"num_layers": 2, "num_stages": 1, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128, "vocab_size": 128}

  def test_deepseek_builds_and_runs_with_hyper_connections(self):
    devices = cpu_devices(1)
    plain = hp.Hparams(model_name="deepseek3-tiny", **self.SMALL)
    counts = {}
    for name, hparams in (
        ("plain", plain),
        ("mhc", dataclasses.replace(plain, maxtext_overrides="mhc_expansion_rate=4")),
    ):
      cfg, _, graphdef, params = build(hparams, devices)
      counts[name] = sum(leaf.size for leaf in jax.tree.leaves(params))
      logits = jax.jit(lambda p, b, g=graphdef: models.forward(g, p, b, wrap=models.UNWRAPPED))(
          params, batch_of(2, 8, 128)
      )
      self.assertEqual(logits.shape, (2, 8, 128))
      self.assertTrue(bool(jnp.isfinite(logits).all()), name)
    self.assertEqual(cfg.mhc_expansion_rate, 4)
    self.assertGreater(counts["mhc"], counts["plain"])  # each layer's attention and MLP hyper-connections

  def test_refused_for_layers_without_streams(self):
    hparams = hp.Hparams(model_name="simple", maxtext_overrides="mhc_expansion_rate=4", **self.SMALL)
    with self.assertRaisesRegex(ValueError, "does not build mhc_expansion_rate=4"):
      config_lib.build_maxtext_config(hparams)


@pytest.mark.xdist_group(name="models_test.every_pr")
class SuppressFsdpPsumTest(unittest.TestCase):
  """The private JAX function the deferred expert-gradient reduce-scatter patches."""

  def test_jax_still_has_it(self):
    # A rename in jax would turn the deferral off (correct, but one reduce-scatter per microbatch).
    self.assertTrue(models.can_defer_moe_reduce_scatter())

  def test_3d_inputs_keep_their_partial_gradients(self):
    """Without the patch the transpose of a check_vma=False shard_map psums a 3D input's gradient over fsdp."""
    mesh = Mesh(np.asarray(cpu_devices(2)), ("fsdp",))
    weight = jnp.ones((2, 3, 4), jnp.float32)
    x = jax.device_put(jnp.arange(2 * 3 * 4, dtype=jnp.float32).reshape(2, 3, 4) + 1, NamedSharding(mesh, P("fsdp")))
    body = jax.shard_map(
        lambda w, v: jnp.sum(w * v, keepdims=True),
        mesh=mesh,
        in_specs=(P(None, None, None), P("fsdp")),
        out_specs=P("fsdp"),
        check_vma=False,
    )
    grad_fn = jax.jit(jax.grad(lambda w, v: jnp.sum(body(w, v)), argnums=0))
    halves = np.asarray(x).reshape(2, 1, 3, 4)
    summed = grad_fn(weight, x)
    for shard in summed.addressable_shards:
      np.testing.assert_allclose(np.asarray(shard.data), np.broadcast_to(halves.sum(axis=0), (2, 3, 4)))
    with models.suppress_fsdp_psum_of_3d_inputs():
      jax.clear_caches()
      partial = jax.jit(jax.grad(lambda w, v: jnp.sum(body(w, v)), argnums=0))(weight, x)
    jax.clear_caches()
    shards = sorted(partial.addressable_shards, key=lambda shard: mesh.devices.tolist().index(shard.device))
    for index, shard in enumerate(shards):
      np.testing.assert_allclose(np.asarray(shard.data), np.broadcast_to(halves[index], (2, 3, 4)))


@pytest.mark.xdist_group(name="models_test.every_pr")
class TrainStepTest(unittest.TestCase):
  """make_train_step's MPMD branch (a call per microbatch, gradients accumulated) and its SPMD branch, and the loss of
  a microbatch of padding alone."""

  def test_mpmd_and_spmd_branches_take_the_same_step(self):
    """A 2-layer simple_mlp model, 2 microbatches over 2 FSDP devices: the same AdamW first moment after one step."""
    h = hp.Hparams(
        model_name="simple",
        num_layers=2,
        num_stages=1,
        fsdp=2,
        num_microbatches=2,
        per_device_batch_size=2.0,
        max_target_length=8,
        emb_dim=64,
        mlp_dim=128,
        vocab_size=128,
        maxtext_overrides=("dtype=float32",),
    )
    _, _, graphdef, params = build(h, cpu_devices(2))
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    state = ts.create_train_state(params, h.learning_rate)
    batch = jax.device_put(batch_of(4, 8, 128), NamedSharding(graphdef.mesh, P("fsdp")))
    with (
        mock.patch.object(models, "NAMED_COMPUTATION", IDENTITY),
        mock.patch.object(ts, "microbatch_call", lambda fn, call_counter: fn),
    ):
      mpmd, spmd = (
          jax.jit(ts.make_train_step(graphdef, vocab_size=128, num_microbatches=2, mode=mode))(state, batch)[0]
          .opt_state[0]
          .mu
          for mode in (ts.ExecutionMode.MPMD, ts.ExecutionMode.SPMD)
      )
    theirs = dict(jax.tree_util.tree_flatten_with_path(spmd)[0])
    for path, mine in jax.tree_util.tree_flatten_with_path(mpmd)[0]:
      self.assertGreater(float(np.abs(np.asarray(mine)).max()), 0.0, jax.tree_util.keystr(path))  # a step was taken
      self.assertLess(rel_l2(mine, theirs[path]), 1e-5, jax.tree_util.keystr(path))

  def test_a_microbatch_of_padding_alone_has_zero_loss_and_gradients(self):
    """Its loss divided 0 by 0 tokens, and jnp.where's untaken branch sent NaN into the gradients."""
    h = hp.Hparams(
        model_name="simple", num_layers=2, num_stages=1, max_target_length=8, emb_dim=64, mlp_dim=128, vocab_size=128
    )
    _, _, graphdef, params = build(h, cpu_devices(1))
    batch = batch_of(2, 8, 128)
    batch["targets_segmentation"] = np.zeros_like(batch["targets_segmentation"])
    loss, grads = jax.jit(
        jax.value_and_grad(lambda p, b: ts.compute_loss(graphdef, p, b, vocab_size=128, wrap=models.UNWRAPPED))
    )(params, batch)
    self.assertEqual(float(loss), 0.0)
    for path, leaf in jax.tree_util.tree_flatten_with_path(grads)[0]:
      self.assertEqual(float(np.abs(np.asarray(leaf)).max()), 0.0, jax.tree_util.keystr(path))


class DeferredExpertGradTest(unittest.TestCase):
  """MoE expert gradients under FSDP must match the unwrapped step whatever pre-gathering covers."""

  def check_expert_grads(self, h, budgets):
    """Every MoE unit's expert gradients against the unwrapped step's, at each of budgets(unit bytes)."""
    _, _, graphdef, params = build(h, cpu_devices(h.num_stages * h.fsdp))
    # Every stage's units on the one mesh a plain jit runs on.
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    rows = int(h.per_device_batch_size * h.fsdp)
    batch = jax.device_put(batch_of(rows, h.max_target_length, 512), NamedSharding(graphdef.mesh, P("fsdp")))

    def step(params, batch):
      preg = models.pregather_params(graphdef, params, microbatch_rows=batch["inputs"].shape[0], wrap=IDENTITY)
      with models.defer_fsdp_shard_map_psum(graphdef, preg, params):
        carry = models.build_grad_carry(graphdef, params, preg)
        grads = jax.grad(
            lambda p: ts.compute_loss(graphdef, p, batch, vocab_size=512, wrap=IDENTITY, pregathered_params=preg)
        )(carry)
      return models.reduce_scatter_deferred_grads(graphdef, params, preg, grads, num_microbatches=1, wrap=IDENTITY)

    reference = jax.jit(jax.grad(lambda p, b: ts.compute_loss(graphdef, p, b, vocab_size=512, wrap=models.UNWRAPPED)))(
        params, batch
    )
    moe_units = [name for name in params if "DeepSeekMoeBlock_0" in params[name]]
    self.assertTrue(moe_units)  # a renamed MoE block must not pass vacuously
    unit_bytes = {
        name: models._unit_pregather_bytes(  # pylint: disable=protected-access
            graphdef.mesh, params[name], graphdef.fsdp_size, graphdef.config
        )
        for name in params
    }
    saved = models._MAX_UNIT_PREGATHER_BYTES  # pylint: disable=protected-access
    self.addCleanup(setattr, models, "_MAX_UNIT_PREGATHER_BYTES", saved)
    theirs = dict(jax.tree_util.tree_flatten_with_path(reference)[0])
    for budget in budgets(unit_bytes):
      models._MAX_UNIT_PREGATHER_BYTES = budget  # pylint: disable=protected-access
      # The budget is read while tracing, and jit(step) would replay the first budget's trace.
      grads = jax.jit(lambda p, b: step(p, b))(params, batch)  # pylint: disable=unnecessary-lambda
      # Every gradient, not only the experts': under the deferral the shard_map transpose drops the fsdp psum of its
      # 3D inputs (models.suppress_fsdp_psum_of_3d_inputs), and another input that lost its reduction would show here.
      mine = dict(jax.tree_util.tree_flatten_with_path(grads)[0])
      self.assertEqual(sorted(map(jax.tree_util.keystr, mine)), sorted(map(jax.tree_util.keystr, theirs)))
      for path, leaf in mine.items():
        self.assertLess(rel_l2(leaf, theirs[path]), 1e-4, (budget, jax.tree_util.keystr(path)))

  def test_deferred_expert_grads_with_everything_pregathered(self):
    """Every unit gathered: the step defers the experts' reduce-scatter to the end of the step, and every gradient
    matches the unwrapped step's."""
    self.check_expert_grads(
        deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=1, per_device_batch_size=1.0),
        lambda b: (1 << 30,),
    )

  def test_an_moe_layer_over_budget_defers_nothing(self):
    """Only embed and unembed fit: the MoE layer's experts are not gathered, so their reduce-scatter must stay in
    the microbatch (deferring it was the case that dropped the FSDP reduction of the expert gradients; its gradients
    against the unwrapped step's: test_expert_grads_whatever_is_pregathered, scheduled)."""
    h = deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=1, per_device_batch_size=1.0)
    _, _, graphdef, params = build(h, cpu_devices(4))
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    budget = sum(
        models._unit_pregather_bytes(  # pylint: disable=protected-access
            graphdef.mesh, params[name], graphdef.fsdp_size, graphdef.config
        )
        for name in ("embed", "unembed")
    )
    saved = models._MAX_UNIT_PREGATHER_BYTES  # pylint: disable=protected-access
    self.addCleanup(setattr, models, "_MAX_UNIT_PREGATHER_BYTES", saved)
    models._MAX_UNIT_PREGATHER_BYTES = budget  # pylint: disable=protected-access
    pregathered = jax.eval_shape(lambda p: models.pregather_params(graphdef, p, microbatch_rows=4, wrap=IDENTITY), params)
    self.assertFalse(models._defers_moe_reduce_scatter(graphdef, params, pregathered))  # pylint: disable=protected-access

  # every PR: test_deferred_expert_grads_with_everything_pregathered and test_an_moe_layer_over_budget_defers_nothing
  @pytest.mark.scheduled_only
  def test_expert_grads_whatever_is_pregathered(self):
    # Every unit; only embed and unembed (the MoE layer over budget: the case that dropped the FSDP
    # reduction of the expert gradients); nothing.
    self.check_expert_grads(
        deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=1, per_device_batch_size=1.0),
        lambda b: (1 << 30, b["embed"] + b["unembed"], 1),
    )

  # every PR: test_deferred_expert_grads_with_everything_pregathered (one stage) and
  # test_a_microbatch_the_stage_cannot_split_defers_nothing; two stages compile for 20 s on one core.
  @pytest.mark.scheduled_only
  def test_one_moe_unit_pregathered_and_another_not(self):
    """Two stages: every unit, then a budget only stage 0 (embed, layer0, MoE layer1) fits, so that stage 1 (MoE
    layer2 and layer3, unembed) is not gathered. Gathering layer1's experts deferred the psum of every expert weight,
    so layer2's and layer3's were never reduced."""
    self.check_expert_grads(
        deepseek3_tiny(
            num_layers=4, num_stages=2, fsdp=2, num_microbatches=1, per_device_batch_size=1.0, stage_layer_counts=(2, 2)
        ),
        lambda b: (1 << 30, b["embed"] + b["layer0"] + b["layer1"]),
    )

  # every PR: test_deferred_expert_grads_with_everything_pregathered, the deferral this falls back from; the
  # fallback matters when a jax upgrade renames the function.
  @pytest.mark.scheduled_only
  def test_expert_grads_without_the_private_jax_function(self):
    """If jax renames the function the deferral patches, every expert gradient is reduced in its microbatch."""
    with mock.patch.object(models, "can_defer_moe_reduce_scatter", lambda: False):
      self.check_expert_grads(
          deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=1, per_device_batch_size=1.0),
          lambda b: (1 << 30,),
      )

  def defers_by_microbatch_rows(self, graphdef, params):
    """Whether the expert gradients' reduce-scatter is deferred, for microbatches of 2 and of 4 rows."""

    def defers(rows):
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(graphdef, p, microbatch_rows=rows, wrap=IDENTITY), params
      )
      return models._defers_moe_reduce_scatter(graphdef, params, pregathered)  # pylint: disable=protected-access

    return defers(2), defers(4)

  def test_a_microbatch_the_stage_cannot_split_defers_nothing(self):
    """2-row microbatches on 4 devices: MaxText's MoE runs all of a microbatch on every device, and the deferred
    reduce-scatter added up 4 copies of the expert gradients. It is not deferred there; still deferred for 4 rows.
    (test_microbatch_the_stage_cannot_split, scheduled, compares that step's gradients with SPMD's; TrainStepTest
    runs both branches of make_train_step on every PR.)"""
    h = deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=4, per_device_batch_size=2.0)
    _, _, graphdef, params = build(h, cpu_devices(4))
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    self.assertEqual(self.defers_by_microbatch_rows(graphdef, params), (False, True))

  @pytest.mark.scheduled_only  # every PR: test_a_microbatch_the_stage_cannot_split_defers_nothing
  def test_microbatch_the_stage_cannot_split(self):
    """2-row microbatches on 4 devices: MaxText's MoE runs all of a microbatch on every device, and the deferred
    reduce-scatter added up 4 copies of the expert gradients. make_train_step's MPMD branch against its SPMD branch,
    on the step-1 gradients in AdamW's first moment."""
    h = deepseek3_tiny(num_layers=2, num_stages=1, fsdp=4, num_microbatches=4, per_device_batch_size=2.0)
    _, _, graphdef, params = build(h, cpu_devices(4))
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    state = ts.create_train_state(params, h.learning_rate)
    batch = jax.device_put(batch_of(8, h.max_target_length, 512), NamedSharding(graphdef.mesh, P("fsdp")))
    with (
        mock.patch.object(models, "NAMED_COMPUTATION", IDENTITY),
        mock.patch.object(ts, "microbatch_call", lambda fn, call_counter: fn),
    ):
      mpmd, spmd = (
          jax.jit(ts.make_train_step(graphdef, vocab_size=512, num_microbatches=4, mode=mode))(state, batch)[0]
          .opt_state[0]
          .mu
          for mode in (ts.ExecutionMode.MPMD, ts.ExecutionMode.SPMD)
      )
    theirs = dict(jax.tree_util.tree_flatten_with_path(spmd)[0])
    for path, mine in jax.tree_util.tree_flatten_with_path(mpmd)[0]:
      self.assertLess(rel_l2(mine, theirs[path]), 1e-4, jax.tree_util.keystr(path))

    # Still deferred for microbatches of 4 rows.
    self.assertEqual(self.defers_by_microbatch_rows(graphdef, params), (False, True))

  def test_not_deferred_under_explicit_sharding(self):
    """Under --shard_mode=explicit the expert gradients' reduce-scatter never defers: the deferral drops the psum JAX's
    transpose of a check_vma=False shard_map adds to an auto-sharded input, which is not verified under sharding in
    types. test_microbatch_the_stage_cannot_split's stage, whose 4-row microbatches defer under auto: under explicit
    the same expert weights are still pre-gathered, and only the deferral is off."""
    self.enterContext(jax_own_sharding_constraint())
    pregathered_experts, deferred = {}, {}
    for shard_mode in ("auto", "explicit"):
      h = deepseek3_tiny(
          num_layers=2, num_stages=1, fsdp=4, num_microbatches=4, per_device_batch_size=2.0, shard_mode=shard_mode
      )
      _, _, graphdef, params = build(h, cpu_devices(4))
      self.assertEqual(mesh_utils.is_explicit_mesh(graphdef.mesh), shard_mode == "explicit")
      params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
      with jax.set_mesh(graphdef.mesh):  # as Runnable.lower traces the step
        pregathered = jax.eval_shape(
            lambda p, g=graphdef: models.pregather_params(g, p, microbatch_rows=4, wrap=IDENTITY), params
        )
      experts = pregathered["layer1"]["DeepSeekMoeBlock_0"]["MoeBlock_0"]
      pregathered_experts[shard_mode] = all(experts[name].get_value() is not None for name in ("wi_0", "wi_1", "wo"))
      deferred[shard_mode] = models.should_defer_bwd_reduce_scatter(graphdef, params, pregathered, microbatch_rows=4)
    self.assertEqual(pregathered_experts, {"auto": True, "explicit": True})
    self.assertEqual(deferred, {"auto": True, "explicit": False})

  def check_decoupled_weight_only_pregather(self, fsdp=4, **layers):
    """Stage weights within the pre-gather budget but one byte over the deferred-grad budget (at their bytes the step
    defers): their 3D MoE weights are pre-gathered, their gradients' reduce-scatter is not deferred, and
    make_train_step's MPMD branch gives SPMD's AdamW first moment after two microbatches (one step), each a row a
    device.  `layers`: deepseek3_tiny's layer counts."""
    h = dataclasses.replace(
        deepseek3_tiny(num_layers=2, num_stages=1, fsdp=fsdp, num_microbatches=2, per_device_batch_size=2.0), **layers
    )
    _, _, graphdef, params = build(h, cpu_devices(fsdp))
    params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
    state = ts.create_train_state(params, h.learning_rate)
    rows = 2 * fsdp  # per_device_batch_size 2: two microbatches of a row a device
    batch = jax.device_put(batch_of(rows, h.max_target_length, 512), NamedSharding(graphdef.mesh, P("fsdp")))
    stage_bytes = sum(  # one stage, every unit gathered
        models._unit_pregather_bytes(  # pylint: disable=protected-access
            graphdef.mesh, unit_params, graphdef.fsdp_size, graphdef.config
        )
        for unit_params in params.values()
    )
    with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1 << 30):
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(graphdef, p, microbatch_rows=fsdp, wrap=IDENTITY), params
      )
      self.assertIsNotNone(pregathered)
      moe_units = [name for name in params if "DeepSeekMoeBlock_0" in params[name]]
      self.assertTrue(moe_units)
      for unit in moe_units:
        moe_preg = pregathered[unit]["DeepSeekMoeBlock_0"]["MoeBlock_0"]
        for kernel in ("wi_0", "wi_1", "wo"):
          self.assertIsNotNone(moe_preg[kernel].get_value(), (unit, kernel))
      with mock.patch.object(models, "_MAX_UNIT_DEFER_GRAD_BYTES", stage_bytes):  # deferred at the stage's bytes
        self.assertTrue(models.should_defer_bwd_reduce_scatter(graphdef, params, pregathered, microbatch_rows=fsdp))

    with (
        mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1 << 30),
        mock.patch.object(models, "_MAX_UNIT_DEFER_GRAD_BYTES", stage_bytes - 1),
    ):
      self.assertFalse(models.should_defer_bwd_reduce_scatter(graphdef, params, pregathered, microbatch_rows=fsdp))

      with (
          mock.patch.object(models, "NAMED_COMPUTATION", IDENTITY),
          mock.patch.object(ts, "microbatch_call", lambda fn, call_counter: fn),
      ):
        mpmd, spmd = (
            jax.jit(ts.make_train_step(graphdef, vocab_size=512, num_microbatches=2, mode=mode))(state, batch)[0]
            .opt_state[0]
            .mu
            for mode in (ts.ExecutionMode.MPMD, ts.ExecutionMode.SPMD)
        )
    theirs = dict(jax.tree_util.tree_flatten_with_path(spmd)[0])
    for path, mine in jax.tree_util.tree_flatten_with_path(mpmd)[0]:
      self.assertLess(rel_l2(mine, theirs[path]), 1e-4, jax.tree_util.keystr(path))

  def test_decoupled_weight_only_pregather(self):
    """One MoE layer over two FSDP devices: the decoupled pre-gather's decision and its gradients against SPMD's on
    every PR."""
    self.check_decoupled_weight_only_pregather(fsdp=2, num_layers=1, first_num_dense_layers=0)

  @pytest.mark.scheduled_only  # every PR: test_decoupled_weight_only_pregather (one MoE layer, two devices)
  def test_decoupled_weight_only_pregather_matches_spmd_grads(self):
    """When stage weights fit the pre-gather budget but exceed the deferred-grad budget, 3D MoE weights still
    pre-gather once per step while their gradients reduce-scatter per microbatch and match SPMD (a dense layer, then
    an MoE layer)."""
    self.check_decoupled_weight_only_pregather(num_layers=2)

  def test_partial_stage_still_pregathers_fitting_moe_weights(self):
    """When stage 0 fits the budget and stage 1 does not, stage 0 still pre-gathers its 3D MoE weights while
    deferred reduce-scatter stays off globally."""
    h = deepseek3_tiny(
        num_layers=4, num_stages=2, fsdp=2, num_microbatches=1, per_device_batch_size=1.0, stage_layer_counts=(2, 2)
    )
    _, _, graphdef, params = build(h, cpu_devices(4))
    unit_bytes = {
        name: models._unit_pregather_bytes(  # pylint: disable=protected-access
            graphdef.mesh, unit_params, graphdef.fsdp_size, graphdef.config
        )
        for name, unit_params in params.items()
    }
    stage0_budget = unit_bytes["embed"] + unit_bytes["layer0"] + unit_bytes["layer1"]
    with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", stage0_budget):
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(graphdef, p, microbatch_rows=2, wrap=IDENTITY), params
      )
      self.assertIsNotNone(pregathered["layer1"])
      moe_preg = pregathered["layer1"]["DeepSeekMoeBlock_0"]["MoeBlock_0"]
      for kernel in ("wi_0", "wi_1", "wo"):
        self.assertIsNotNone(moe_preg[kernel].get_value(), kernel)
      self.assertIsNone(pregathered["layer2"])
      self.assertFalse(models.should_defer_bwd_reduce_scatter(graphdef, params, pregathered, microbatch_rows=2))

  def test_pregather_and_defer_grad_budgets_scale_by_device_kind(self):
    """TPU7x and TPU v5p allow 64 GiB of gathered weights plus resident state while capping deferred grad RS at 24 GiB
    of gathered weights; elsewhere, and for a test's budget, the pre-gather budget is on the gathered weights alone."""

    def fake_mesh(kind: str):
      return type("_FakeMesh", (), {"devices": np.asarray([type("D", (), {"device_kind": kind})()])})()

    for kind in ("TPU7x", "TPU v5p"):
      self.assertEqual(models._stage_pregather_budget_bytes(fake_mesh(kind)), 64 * 1024**3)  # pylint: disable=protected-access
      self.assertTrue(models._budget_counts_resident_state(fake_mesh(kind)))  # pylint: disable=protected-access
      self.assertEqual(models._stage_defer_grad_budget_bytes(fake_mesh(kind)), 24 * 1024**3)  # pylint: disable=protected-access
    for kind in ("TPU v6e", "Trillium"):
      self.assertEqual(models._stage_pregather_budget_bytes(fake_mesh(kind)), 8 * 1024**3)  # pylint: disable=protected-access
      self.assertFalse(models._budget_counts_resident_state(fake_mesh(kind)))  # pylint: disable=protected-access
      self.assertEqual(models._stage_defer_grad_budget_bytes(fake_mesh(kind)), 8 * 1024**3)  # pylint: disable=protected-access
    self.assertEqual(models._stage_pregather_budget_bytes(fake_mesh("cpu")), 2 * 1024**3)  # pylint: disable=protected-access
    self.assertFalse(models._budget_counts_resident_state(fake_mesh("cpu")))  # pylint: disable=protected-access
    self.assertEqual(models._stage_defer_grad_budget_bytes(fake_mesh("cpu")), 2 * 1024**3)  # pylint: disable=protected-access
    with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1 << 30):
      self.assertEqual(models._stage_pregather_budget_bytes(fake_mesh("TPU7x")), 1 << 30)  # pylint: disable=protected-access
      self.assertFalse(models._budget_counts_resident_state(fake_mesh("TPU7x")))  # pylint: disable=protected-access

  def test_v7x_pregather_budget_counts_params_optimizer_state_and_grads(self):
    """On TPU v7x / v5p the pre-gather budget covers a stage's gathered weights (float32 here) plus four copies of
    each at-rest shard in weight_dtype (bfloat16 here): the params, AdamW's mu and nu, and the accumulated grads, laid
    out as create_train_state's state is sharded. The stage pre-gathers at exactly that sum, not one byte under."""
    h = dataclasses.replace(
        deepseek3_tiny(num_layers=2, num_stages=1, fsdp=2),
        maxtext_overrides=("dtype=float32", "weight_dtype=bfloat16"),
    )
    graphdef, params = abstract_build(h, cpu_devices(2))
    mesh, fsdp = graphdef.mesh, graphdef.fsdp_size
    state = jax.eval_shape(lambda p: ts.create_train_state(p, h.learning_rate), params)
    shardings = models.shard_tree_on_fsdp(mesh, state, fsdp)

    def device_bytes(tree, tree_shardings):
      leaves, specs = jax.tree.leaves(tree), jax.tree.leaves(tree_shardings)
      self.assertEqual(len(leaves), len(specs))
      return sum(int(np.prod(s.shard_shape(leaf.shape))) * leaf.dtype.itemsize for leaf, s in zip(leaves, specs))

    params_bytes = device_bytes(state.params, shardings.params)
    mu_bytes = device_bytes(state.opt_state[0].mu, shardings.opt_state[0].mu)
    nu_bytes = device_bytes(state.opt_state[0].nu, shardings.opt_state[0].nu)
    resident = sum(
        models._unit_resident_state_bytes(mesh, unit_params, fsdp)  # pylint: disable=protected-access
        for unit_params in params.values()
    )
    self.assertEqual(resident, 2 * params_bytes + mu_bytes + nu_bytes)  # the grads are laid out as the params
    as_float32 = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, jnp.float32), params)
    self.assertEqual(
        sum(
            models._unit_resident_state_bytes(mesh, unit_params, fsdp)  # pylint: disable=protected-access
            for unit_params in as_float32.values()
        ),
        2 * resident,
    )

    gathered = sum(
        models._unit_pregather_bytes(mesh, unit_params, fsdp, graphdef.config)  # pylint: disable=protected-access
        for unit_params in params.values()
    )
    with mock.patch.object(models, "_budget_counts_resident_state", lambda mesh: True):
      for budget, pregathers in ((gathered + resident, True), (gathered + resident - 1, False)):
        with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", budget):
          pregathered = jax.eval_shape(
              lambda p: models.pregather_params(graphdef, p, microbatch_rows=2, wrap=IDENTITY), params
          )
        self.assertEqual(pregathered is not None, pregathers, budget)

  def test_defers_at_exactly_the_moe_stage_bytes(self):
    """The deferred-grad budget is against the pre-gathered bytes of the stages holding MoE layers: deferred at
    exactly the MoE stage's bytes, not one byte under, whatever the dense-only stage gathers (here more)."""
    h = deepseek3_tiny(num_layers=2, num_stages=2, fsdp=2, moe_mlp_dim=8)  # stage 0: embed, dense layer0
    graphdef, params = abstract_build(h, cpu_devices(4))
    unit_bytes = {
        name: models._unit_pregather_bytes(  # pylint: disable=protected-access
            graphdef.mesh, unit_params, graphdef.fsdp_size, graphdef.config
        )
        for name, unit_params in params.items()
    }
    moe_stage = unit_bytes["layer1"] + unit_bytes["unembed"]
    self.assertGreater(unit_bytes["embed"] + unit_bytes["layer0"], moe_stage)
    with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1 << 30):
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(graphdef, p, microbatch_rows=2, wrap=IDENTITY), params
      )
      for budget, defers in ((moe_stage, True), (moe_stage - 1, False)):
        with mock.patch.object(models, "_MAX_UNIT_DEFER_GRAD_BYTES", budget):
          self.assertEqual(
              models.should_defer_bwd_reduce_scatter(graphdef, params, pregathered, microbatch_rows=2), defers, budget
          )

  def test_mla_lora_axes_shard_over_fsdp_and_expert_with_fsdp_fallback(self):
    """MLA q_lora/kv_lora kernels shard over (fsdp, expert), falling back to fsdp when indivisible by both."""
    mesh = Mesh(np.asarray(cpu_devices(4)).reshape((2, 2)), ("fsdp", "expert"))
    wq_b = jax.ShapeDtypeStruct((1536, 16, 32), jnp.bfloat16)
    wq_b_sharding = models.leaf_shardings(mesh, wq_b, fsdp_size=2, logical_axes=("q_lora", "q_heads", "kv"))
    self.assertEqual(wq_b_sharding.sharded.spec, P(("fsdp", "expert"), None, None))
    self.assertEqual(wq_b_sharding.gathered.spec, P(None, None, None))
    self.assertTrue(wq_b_sharding.needs_gather)

    wkv_b = jax.ShapeDtypeStruct((512, 16, 32), jnp.bfloat16)
    wkv_b_sharding = models.leaf_shardings(mesh, wkv_b, fsdp_size=2, logical_axes=("kv_lora", "kv_heads", "dim"))
    self.assertEqual(wkv_b_sharding.sharded.spec, P(("fsdp", "expert"), None, None))
    self.assertTrue(wkv_b_sharding.needs_gather)

    # Divisible by fsdp=2 but not fsdp*expert=4: fall back to fsdp alone.
    wkv_odd = jax.ShapeDtypeStruct((6, 16, 32), jnp.bfloat16)
    wkv_odd_sharding = models.leaf_shardings(mesh, wkv_odd, fsdp_size=2, logical_axes=("kv_lora", "kv_heads", "dim"))
    self.assertEqual(wkv_odd_sharding.sharded.spec, P("fsdp", None, None))
    self.assertTrue(wkv_odd_sharding.needs_gather)

    # Indivisible by fsdp=2 too: replicated, so nothing to gather.
    wq_prime = jax.ShapeDtypeStruct((5, 16, 32), jnp.bfloat16)
    wq_prime_sharding = models.leaf_shardings(mesh, wq_prime, fsdp_size=2, logical_axes=("q_lora", "q_heads", "kv"))
    self.assertEqual(wq_prime_sharding.sharded.spec, P(None, None, None))
    self.assertFalse(wq_prime_sharding.needs_gather)

  def test_mla_lora_axes_of_a_deepseek3_tiny_layer(self):
    """A 1-layer deepseek3_tiny's MLA kernels carry MaxText's q_lora / kv_lora axes, and shard_tree_on_fsdp (computing
    shardings, moving nothing) shards them: q_lora (32) over (fsdp, expert), kv_lora (6 here) over fsdp alone."""
    h = dataclasses.replace(
        deepseek3_tiny(num_layers=1, num_stages=1, fsdp=2, expert=2),
        maxtext_overrides=("dtype=float32", "kv_lora_rank=6"),
    )
    graphdef, params = abstract_build(h, cpu_devices(4))
    shardings = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=False)
    lora = {}
    for path, node in jax.tree_util.tree_flatten_with_path(params, is_leaf=models._is_nnx_variable)[0]:  # pylint: disable=protected-access
      axes = models._extract_logical_axes(node)  # pylint: disable=protected-access
      if axes and axes[0] in ("q_lora", "kv_lora"):
        lora[jax.tree_util.keystr(path)] = axes
    attention = "['layer0']['self_attention']"
    self.assertEqual(
        lora,
        {
            f"{attention}['wq_b']['kernel']": ("q_lora", "q_heads", "kv"),
            f"{attention}['wkv_b']['kernel']": ("kv_lora", "kv_heads", "kv_head_dim"),
        },
    )
    attention_shardings = shardings["layer0"]["self_attention"]
    self.assertEqual(attention_shardings["wq_b"]["kernel"].get_value().spec, P(("fsdp", "expert"), None, None))
    self.assertEqual(attention_shardings["wkv_b"]["kernel"].get_value().spec, P("fsdp", None, None))


@pytest.mark.xdist_group(name="models_test.every_pr")
class InitSplitTest(unittest.TestCase):

  def test_no_unsharded_weights_left_on_device_0(self):
    """MaxText's Attention outlives the split (its query_init closure is in the GraphDef): each layer used to leave
    its unsharded float32 q/k/v/o kernels on device 0, 5 GiB for llama3.1-8b."""
    h = hp.Hparams(
        model_name="llama3.1-8b",
        num_layers=2,
        num_stages=2,
        fsdp=2,
        num_microbatches=2,
        per_device_batch_size=1.0,
        max_target_length=16,
        emb_dim=128,
        mlp_dim=256,
        vocab_size=512,
    )
    devices = cpu_devices(4)
    topology = mesh_utils.create_stage_meshes(devices, h.num_stages, h.fsdp)
    name_to_mesh = mesh_utils.create_name_to_mesh_assignment(num_layers=h.num_layers, num_stages=h.num_stages)

    def shard_unit(name, unit_params):  # as runner.build places each unit on its stage's mesh
      return models.shard_tree_on_fsdp(topology.meshes[name_to_mesh[name]], unit_params, h.fsdp, device_put=True)

    before = {id(a) for a in jax.live_arrays()}
    _, _, _, params = build(h, devices, unit_shard_fn=shard_unit)
    gc.collect()
    held = {id(a) for a in jax.tree_util.tree_leaves(params)}
    left = [
        (a.shape, str(a.dtype))
        for a in jax.live_arrays()
        if id(a) not in before | held and devices[0] in a.devices() and a.nbytes >= 1024
    ]
    self.assertEqual(left, [])  # RNG keys and scalars stay; no weights


def by_path(tree):
  """The leaves of `tree` (an nnx.State, or a nested dict such as batch_split.WEIGHT_SPECS) by their keystr path."""
  pure = nnx.to_pure_dict(tree) if isinstance(tree, nnx.State) else tree
  return {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_flatten_with_path(pure)[0]}


class BatchSplitTest(unittest.TestCase):
  """--batch_split: the weights' layout on a batch-split stage mesh, what pre-gathers, and what forward hands the layer.

  MaxText's batch-split layer runs Splash attention, a Pallas TPU kernel that does not lower on CPU, so no test here
  runs it.
  """

  # Logical axes, shape, and the at-rest spec with fsdp_only (a batch-split layer's weights) and without it. Each
  # FSDP-shardable dim divides by fsdp x expert, so only the flag decides between the two.
  LAYOUTS = (
      (("embed", "mlp"), (128, 64), P("fsdp", None), P(("fsdp", "expert"), None)),
      (("q_lora", "q_heads", "kv"), (32, 4, 192), P("fsdp", None, None), P(("fsdp", "expert"), None, None)),
      (("heads", "kv", "embed"), (4, 128, 128), P(None, None, "fsdp"), P(None, None, ("fsdp", "expert"))),
      (("expert_only", "embed_moe", None), (16, 128, 64), P("expert", "fsdp", None), P("expert", "fsdp", None)),
      (("expert_only", None, "embed_moe"), (16, 64, 128), P("expert", None, "fsdp"), P("expert", None, "fsdp")),
  )

  def test_leaf_shardings_shard_non_expert_weights_over_fsdp_alone(self):
    """With fsdp_only (a batch-split layer's weights) a non-expert weight is FSDP-sharded over fsdp alone, replicated
    over expert, as MaxText's batch-split layer gathers it; without it, over fsdp x expert. The flag decides, not the
    mesh: on a batch-split stage mesh the units that do not run the batch-split layer (the embedding, the dense layers,
    the output head) keep fsdp x expert, as on a mesh built without --batch_split. An expert weight keeps its expert dim
    on expert and its embed dim on fsdp either way."""
    devices = cpu_devices(4)
    batch_split_mesh = mesh_utils.create_stage_meshes(devices, 1, 2, 2, batch_split=True).meshes["m0"]
    plain_mesh = mesh_utils.create_stage_meshes(devices, 1, 2, 2).meshes["m0"]
    self.assertEqual(
        (batch_split_mesh.axis_names, plain_mesh.axis_names), (("data", "fsdp", "expert"), ("fsdp", "expert"))
    )
    for logical_axes, shape, fsdp_only_spec, spec in self.LAYOUTS:
      leaf = jax.ShapeDtypeStruct(shape, jnp.float32)
      expert = "expert_only" in logical_axes
      for mesh in (batch_split_mesh, plain_mesh):
        for fsdp_only in (True, False):
          with self.subTest(logical_axes=logical_axes, mesh=mesh.axis_names, fsdp_only=fsdp_only):
            flag = {"fsdp_only": True} if fsdp_only else {}  # off by default
            sharding = models.leaf_shardings(mesh, leaf, fsdp_size=2, logical_axes=logical_axes, **flag)
            self.assertEqual(sharding.sharded.spec, fsdp_only_spec if fsdp_only else spec)
            self.assertEqual(
                models.shard_leaf_on_fsdp(mesh, leaf, 2, logical_axes=logical_axes, **flag), sharding.sharded
            )
            # Gathering undoes FSDP only: an expert weight's expert dim stays partitioned.
            self.assertEqual(sharding.gathered.spec, P("expert", None, None) if expert else P(*[None] * len(shape)))
            self.assertEqual(sharding.expert_sharded, expert)
            self.assertTrue(sharding.needs_gather)

  def test_batch_split_layers_rest_as_the_layer_gathers_them(self):
    """Each batch-split layer's parameters, laid out at rest on their stage's mesh as runner.build places them
    (shard_tree_on_fsdp, fsdp_only for the units batch_split.unit_names gives), are batch_split.WEIGHT_SPECS, the
    explicit-sharding island's in_sharding: entering the island moves no bytes. Of WEIGHT_SPECS, only the routing bias is
    not a parameter: it is a moe.MoEBiasVar of the layer's rest, which the layer reads but does not train."""
    h = deepseek3_tiny_batch_split()
    cfg, topology, graphdef, params = build(h, cpu_devices(4))
    name_to_mesh = mesh_utils.create_name_to_mesh_assignment(num_layers=h.num_layers, num_stages=h.num_stages)
    want = by_path(batch_split.WEIGHT_SPECS)
    bias = "['DeepSeekMoeBlock_0']['MoeBlock_0']['gate']['bias']"
    units = [name for name in params if models._is_batch_split_unit(graphdef, name)]  # pylint: disable=protected-access
    self.assertEqual(units, ["layer1", "layer2", "layer3"])
    for layer_index in (1, 2, 3):
      name = mesh_utils.layer_name(layer_index)
      rest_bias = graphdef.layer_rests[layer_index]["DeepSeekMoeBlock_0"]["MoeBlock_0"]["gate"]["bias"]
      self.assertIsInstance(rest_bias, moe.MoEBiasVar)
      mesh = topology.meshes[name_to_mesh[name]]
      at_rest = by_path(
          models.shard_tree_on_fsdp(mesh, params[name], h.fsdp, fsdp_only=name in batch_split.unit_names(cfg))
      )
      ndims = {path: leaf.ndim for path, leaf in by_path(params[name]).items()}
      self.assertEqual(sorted(at_rest), sorted(set(want) - {bias}), name)
      # Compared as shardings, not specs (WEIGHT_SPECS writes P(None) where the layout writes P()). That would hide a
      # difference over a size-1 axis, so the stage has 2 devices on each axis WEIGHT_SPECS names: fsdp and expert.
      self.assertEqual(dict(mesh.shape), {"data": 1, "fsdp": 2, "expert": 2})
      moved = [
          (path, sharding.spec, want[path])
          for path, sharding in at_rest.items()
          if not sharding.is_equivalent_to(NamedSharding(mesh, want[path]), ndims[path])
      ]
      self.assertEqual(moved, [], name)

  def test_train_state_rests_fsdp_only_in_the_batch_split_layers_alone(self):
    """The train state's layout, as runner.build gives the step (shard_tree_on_fsdp with fsdp_only_units=
    batch_split.unit_names): each batch-split layer's parameters and both AdamW moments rest as batch_split.WEIGHT_SPECS,
    and the other units' -- the embedding, the dense layer and the output head -- as on a stage mesh built without
    --batch_split, over fsdp x expert, on the same batch-split mesh."""
    h = deepseek3_tiny_batch_split()
    devices = cpu_devices(4)
    cfg, topology, _, params = build(h, devices)
    mesh = topology.meshes["m0"]
    plain_mesh = mesh_utils.create_stage_meshes(devices, 1, 2, 2).meshes["m0"]
    units = batch_split.unit_names(cfg)
    self.assertEqual(units, {"layer1", "layer2", "layer3"})
    shardings = models.shard_tree_on_fsdp(
        mesh, ts.create_train_state(params, h.learning_rate), h.fsdp, fsdp_only_units=units
    )
    adam = shardings.opt_state[0]
    self.assertEqual((shardings.step, adam.count), (NamedSharding(mesh, P()),) * 2)
    # As in test_batch_split_layers_rest_as_the_layer_gathers_them, compared as shardings on a mesh with 2 devices on
    # each of fsdp and expert.
    self.assertEqual(dict(mesh.shape), {"data": 1, "fsdp": 2, "expert": 2})
    weight_specs = by_path(batch_split.WEIGHT_SPECS)
    moved = []
    for unit, unit_params in params.items():
      if unit in units:
        want = {path: NamedSharding(mesh, spec) for path, spec in weight_specs.items()}
      else:
        plain = by_path(models.shard_tree_on_fsdp(plain_mesh, unit_params, h.fsdp))
        want = {path: NamedSharding(mesh, sharding.spec) for path, sharding in plain.items()}
      ndims = {path: leaf.ndim for path, leaf in by_path(unit_params).items()}
      for tree_name, tree in (("params", shardings.params), ("mu", adam.mu), ("nu", adam.nu)):
        at_rest = by_path(tree[unit])
        self.assertEqual(sorted(at_rest), sorted(ndims), (unit, tree_name))
        moved += [
            (unit, tree_name, path, sharding.spec)
            for path, sharding in at_rest.items()
            if not sharding.is_equivalent_to(want[path], ndims[path])
        ]
    self.assertEqual(moved, [])
    # Not replicated over expert, unlike the batch-split layers' non-expert weights: an embedding dim over fsdp x expert.
    over_both = {
        ("embed", "['embedding']"): P(None, ("fsdp", "expert")),
        ("layer0", "['mlp']['wi_0']['kernel']"): P(("fsdp", "expert"), None),
        ("unembed", "['logits_dense']['kernel']"): P(("fsdp", "expert"), None),
    }
    for tree in (shardings.params, adam.mu, adam.nu):
      self.assertEqual({(unit, path): by_path(tree[unit])[path].spec for unit, path in over_both}, over_both)

  def test_pregather_skips_the_batch_split_layers(self):
    """A batch-split layer all-gathers its weights itself (deepseek_batchsplit.gather_weights), so pregather_params
    gives it no pre-gathered copy; the embedding, the dense layer and the output head are still pre-gathered. With the
    schedule off, the same parameters on the same mesh pre-gather every unit: the schedule skips them, not the budget.
    """
    h = deepseek3_tiny_batch_split()
    _, _, graphdef, params = build(h, cpu_devices(4))
    # A microbatch: a stage's 16 rows (per_device_batch_size 4 x 4 devices) over 2 microbatches, 2 rows for each of
    # the stage's 4 fsdp x expert devices.
    rows = 8

    def pregathered_units(gdef):
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(gdef, p, microbatch_rows=rows, wrap=IDENTITY), params
      )
      return {name: unit is not None for name, unit in pregathered.items()}

    self.assertEqual(
        pregathered_units(graphdef),
        {"embed": True, "layer0": True, "layer1": False, "layer2": False, "layer3": False, "unembed": True},
    )
    unsplit = dataclasses.replace(
        graphdef, config=config_lib.build_maxtext_config(dataclasses.replace(h, batch_split=False))
    )
    self.assertEqual(set(pregathered_units(unsplit).values()), {True})

  def test_is_batch_split_unit(self):
    """The decoder layers past first_num_dense_layers, by their unit name; never the dense layer or another unit."""
    h = deepseek3_tiny_batch_split()
    _, _, graphdef, _ = build(h, cpu_devices(4))
    is_batch_split_unit = models._is_batch_split_unit  # pylint: disable=protected-access
    self.assertEqual(
        {name: is_batch_split_unit(graphdef, name) for name in ("layer0", "layer1", "layer3")},
        {"layer0": False, "layer1": True, "layer3": True},
    )
    for name in ("embed", "unembed", "pre_m0", "post_m1", "layer", "layer1_bwd"):
      self.assertFalse(is_batch_split_unit(graphdef, name), name)
    unsplit = dataclasses.replace(
        graphdef, config=config_lib.build_maxtext_config(dataclasses.replace(h, batch_split=False))
    )
    self.assertFalse(is_batch_split_unit(unsplit, "layer1"))

  def test_forward_hands_each_moe_layer_to_the_batch_split_layer(self):
    """forward runs each MoE layer as batch_split.apply_layer, on the stage mesh, with the token positions and the
    layer's own parameters as they come in: not cast, not pre-gathered and not checkpointed, as the batch-split layer
    casts, gathers and saves its residuals itself. The dense layer still runs MaxText's layer, checkpointed under
    --remat. apply_layer is replaced by a stand-in that records what it is given: it refuses CPU devices, on which
    MaxText's layer does not lower."""
    h = deepseek3_tiny_batch_split(remat=True, remat_policy="save_dot_except_mlp")
    _, _, graphdef, params = build(h, cpu_devices(4))
    calls, traced = [], {}

    def stand_in(config, mesh, weights, hidden_states, positions):
      calls.append((config, mesh, weights, positions))
      return hidden_states

    def run(p, b):
      traced.update(params=p, batch=b)
      return models.forward(graphdef, p, b, wrap=IDENTITY)

    with mock.patch.object(batch_split, "apply_layer", stand_in):
      jaxpr = jax.make_jaxpr(run)(params, batch_of(8, h.max_target_length, h.vocab_size))
    self.assertEqual(jaxpr.out_avals[0].shape, (8, 16, 512))
    self.assertEqual(len(calls), 3)  # layer1-3
    for layer_index, (config, mesh, weights, positions) in enumerate(calls, start=1):
      name = mesh_utils.layer_name(layer_index)
      self.assertIs(config, graphdef.config)
      self.assertIs(mesh, graphdef.mesh)
      self.assertIs(positions, traced["batch"]["inputs_position"])
      batch_split.check_layer_params(weights, name)
      given = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_flatten_with_path(weights)[0]}
      # The very arrays the step traced: any cast, gather or checkpoint would have made new ones.
      for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.to_pure_dict(traced["params"][name]))[0]:
        self.assertIs(given[jax.tree_util.keystr(path)], leaf, (name, jax.tree_util.keystr(path)))
      rest_bias = graphdef.layer_rests[layer_index]["DeepSeekMoeBlock_0"]["MoeBlock_0"]["gate"]["bias"]
      self.assertIs(given["['DeepSeekMoeBlock_0']['MoeBlock_0']['gate']['bias']"], rest_bias.get_value(), name)
    # The embedding (saving nothing), then the dense layer with the policy; no MoE layer.
    self.assertEqual([policy is None for policy in checkpoint_policies(jaxpr.jaxpr)], [True, False])


class ExplicitShardingTest(unittest.TestCase):
  """--shard_mode=explicit: how the port's own sharding steps lay arrays out, alone and in a training step, and the
  output head's MaxText setting. Each test runs with JAX's own sharding constraint (jax_own_sharding_constraint)."""

  def setUp(self):
    super().setUp()
    self.enterContext(jax_own_sharding_constraint())

  def test_constrain_reshards_on_an_explicit_mesh(self):
    """On a mesh whose axes are Explicit a sharding constraint only asserts the type it is given: _constrain, which the
    pre-gather, its gradients' reduce-scatter and the sharded cast lay their arrays out with, reshards there. The
    result's type is the sharding asked for; its values are the input's."""
    mesh = mesh_utils.create_stage_meshes(cpu_devices(4), 1, 2, 2, explicit=True).meshes["m0"]
    x = jax.device_put(np.arange(32, dtype=np.float32).reshape(8, 4), NamedSharding(mesh, P()))
    sharding = NamedSharding(mesh, P(("fsdp", "expert"), None))
    constrain = models._constrain  # pylint: disable=protected-access
    with jax.set_mesh(mesh):
      jaxpr = jax.make_jaxpr(lambda v: constrain(v, sharding))(x)
      y = jax.jit(lambda v: constrain(v, sharding))(x)
    self.assertEqual([eqn.primitive.name for eqn in jaxpr.jaxpr.eqns], ["reshard"])
    self.assertEqual(jax.typeof(x).sharding.spec, P(None, None))
    self.assertEqual(jax.typeof(y).sharding.spec, P(("fsdp", "expert"), None))
    self.assertEqual(y.sharding, sharding)
    np.testing.assert_array_equal(y, x)

  def test_constrain_is_a_sharding_constraint_on_an_auto_mesh(self):
    """Under --shard_mode=auto _constrain is the sharding constraint it took over from: the type stays as it was (it
    holds no Auto axis), and the partitioner lays the array out as asked."""
    mesh = mesh_utils.create_stage_meshes(cpu_devices(4), 1, 2, 2).meshes["m0"]
    x = jax.device_put(np.arange(32, dtype=np.float32).reshape(8, 4), NamedSharding(mesh, P()))
    sharding = NamedSharding(mesh, P(("fsdp", "expert"), None))
    constrain = models._constrain  # pylint: disable=protected-access
    jaxpr = jax.make_jaxpr(lambda v: constrain(v, sharding))(x)
    (eqn,) = jaxpr.jaxpr.eqns
    self.assertEqual((eqn.primitive.name, eqn.params["sharding"]), ("sharding_constraint", sharding))
    self.assertEqual(jaxpr.out_avals[0].sharding, jax.typeof(x).sharding)
    y = jax.jit(lambda v: constrain(v, sharding))(x)
    self.assertTrue(y.sharding.is_equivalent_to(sharding, 2), y.sharding)
    np.testing.assert_array_equal(y, x)

  def check_step(self, hparams, *, tolerance, budget=None):
    """make_train_step's MPMD branch against its SPMD branch, on the step-1 gradients in AdamW's first moment, for
    `hparams` (one stage of 4 devices: --fsdp of them FSDP, the rest tensor), traced under the stage mesh as
    Runnable.lower does: the gradients within `tolerance`. `budget`, unless None, replaces the pre-gather budget.

    Returns:
      What pregather_params gives the step's 4-row microbatches (shapes).
    """
    _, topology, graphdef, params = build(hparams, cpu_devices(4))
    self.assertTrue(mesh_utils.is_explicit_mesh(graphdef.mesh))
    self.assertEqual(topology.tensor_size, 4 // hparams.fsdp)
    with contextlib.ExitStack() as stack:
      stack.enter_context(jax.set_mesh(graphdef.mesh))
      stack.enter_context(mock.patch.object(models, "NAMED_COMPUTATION", IDENTITY))
      stack.enter_context(mock.patch.object(ts, "microbatch_call", lambda fn, call_counter: fn))
      if budget is not None:
        stack.enter_context(mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", budget))
      params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
      pregathered = jax.eval_shape(
          lambda p: models.pregather_params(graphdef, p, microbatch_rows=4, wrap=IDENTITY), params
      )
      state = ts.create_train_state(params, hparams.learning_rate)
      batch = jax.device_put(batch_of(8, hparams.max_target_length, 512), NamedSharding(graphdef.mesh, P("fsdp")))
      mpmd, spmd = (
          jax.jit(ts.make_train_step(graphdef, vocab_size=512, num_microbatches=2, mode=mode))(state, batch)[0]
          .opt_state[0]
          .mu
          for mode in (ts.ExecutionMode.MPMD, ts.ExecutionMode.SPMD)
      )
    theirs = dict(jax.tree_util.tree_flatten_with_path(spmd)[0])
    for path, mine in jax.tree_util.tree_flatten_with_path(mpmd)[0]:
      self.assertLess(rel_l2(mine, theirs[path]), tolerance, jax.tree_util.keystr(path))
    return pregathered

  def test_pregathered_step(self):
    """The pre-gather and its gradients' reduce-scatter (_bind_pregathered) reshard, where a sharding constraint
    would only assert: deepseek3-tiny with every unit pre-gathered, its expert weights too, their gradients
    reduce-scattered in each microbatch (DeferredExpertGradTest.test_not_deferred_under_explicit_sharding)."""
    h = deepseek3_tiny(
        num_layers=2, num_stages=1, fsdp=4, num_microbatches=2, per_device_batch_size=2.0, shard_mode="explicit"
    )
    pregathered = self.check_step(h, tolerance=1e-4)
    self.assertEqual({name for name, unit in pregathered.items() if unit is None}, set())

  def test_unit_gathers_the_weights_pregather_left_sharded(self):
    """A unit pregather_params did not gather gathers its weights itself (_cast_sharded_layer_params), as
    pregather_params lays them out and with the same reduce-scatter of their gradients: MaxText's layers resolve a
    weight still split over a data-parallel axis only where they hand the dot an out_sharding, which llama's do not
    under tensor parallelism. llama on fsdp=2 x tensor=2 with a pre-gather budget no unit fits: no weight is cast
    sharded (_cast_sharded) as under auto."""
    h = hp.Hparams(
        model_name="llama3.1-8b",
        num_layers=2,
        num_stages=1,
        fsdp=2,
        num_microbatches=2,
        per_device_batch_size=2.0,
        max_target_length=16,
        emb_dim=128,
        mlp_dim=256,
        vocab_size=512,
        maxtext_overrides=("dtype=float32",),
        shard_mode="explicit",
    )
    bind_pregathered, cast_sharded = models._bind_pregathered, models._cast_sharded  # pylint: disable=protected-access
    with (
        mock.patch.object(models, "_bind_pregathered", wraps=bind_pregathered) as gathered_in_unit,
        mock.patch.object(models, "_cast_sharded", wraps=cast_sharded) as cast,
    ):
      self.assertIsNone(self.check_step(h, tolerance=1e-4, budget=1))
    self.assertTrue(gathered_in_unit.called)
    cast.assert_not_called()

  def test_hyper_connections_gather_their_weights_in_the_unit(self):
    """DeepSeek's mHC branches (the dense layer's MLP, the MoE layer's shared experts) hand MaxText's dot no
    out_sharding either, and a kernel left split over fsdp would split the dot's output over fsdp twice. deepseek3-tiny
    with mHC at fsdp=4 and a pre-gather budget no unit fits: the loss and every gradient as under auto. The mixing
    scalars' gradients are about 1e-17 here and round differently, hence the absolute tolerance."""
    out = {}
    for shard_mode in ("auto", "explicit"):
      h = hp.Hparams(
          model_name="deepseek3-tiny",
          first_num_dense_layers=1,
          num_layers=2,
          num_stages=1,
          fsdp=4,
          num_microbatches=1,
          per_device_batch_size=1.0,
          max_target_length=16,
          emb_dim=128,
          mlp_dim=256,
          vocab_size=512,
          maxtext_overrides=("dtype=float32", "mhc_expansion_rate=4"),
          shard_mode=shard_mode,
      )
      _, _, graphdef, params = build(h, cpu_devices(4))
      params = models.shard_tree_on_fsdp(graphdef.mesh, params, graphdef.fsdp_size, device_put=True)
      batch = jax.device_put(batch_of(4, h.max_target_length, 512), NamedSharding(graphdef.mesh, P("fsdp")))

      def loss(p, b, graphdef=graphdef):
        self.assertIsNone(models.pregather_params(graphdef, p, microbatch_rows=4, wrap=IDENTITY))
        return ts.compute_loss(graphdef, p, b, vocab_size=512, wrap=IDENTITY)

      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1))
        if shard_mode == "explicit":
          stack.enter_context(jax.set_mesh(graphdef.mesh))
        out[shard_mode] = jax.device_get(jax.jit(jax.value_and_grad(loss))(params, batch))
    (loss_auto, grads_auto), (loss_explicit, grads_explicit) = out["auto"], out["explicit"]
    self.assertAlmostEqual(float(loss_explicit), float(loss_auto), places=5)
    theirs = dict(jax.tree_util.tree_flatten_with_path(grads_auto)[0])
    for path, mine in jax.tree_util.tree_flatten_with_path(grads_explicit)[0]:
      np.testing.assert_allclose(mine, theirs[path], rtol=1e-4, atol=1e-6, err_msg=jax.tree_util.keystr(path))

  def test_layers_built_under_the_logical_axis_rules_the_step_runs_them_under(self):
    """Under --shard_mode=explicit MaxText's layers resolve some shardings once, when they are built, and hand them to
    their dots as out_sharding. models.build_context, under which runner.build builds the MPMD model, enters the logical
    axis rules the step runs the layers under, so that the simple block splits its activations over the batch's fsdp
    devices instead of replicating them. Not for a microbatch the stage's devices do not split, which the step runs
    without the rules too (_logical_axis_context), nor under auto, where the layers resolve no such sharding."""
    devices = cpu_devices(4)
    small = {"num_layers": 2, "num_stages": 1, "fsdp": 4, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128}
    for shard_mode, microbatch_rows, spec in (
        ("explicit", 4, P("fsdp", None, None)),
        ("explicit", 2, P(None, None, None)),
        ("auto", 4, None),
    ):
      with self.subTest(shard_mode=shard_mode, microbatch_rows=microbatch_rows):
        cfg = config_lib.build_maxtext_config(
            hp.Hparams(model_name="simple", vocab_size=128, shard_mode=shard_mode, **small)
        )
        mesh = mesh_utils.create_stage_meshes(devices, 1, 4, explicit=shard_mode == "explicit").meshes["m0"]
        with models.build_context(cfg, mesh, microbatch_rows):
          graphdef, params = models.PipelinedTransformer.init_split(
              config=cfg, mesh=mesh, rngs=nnx.Rngs(0), remat_policy="none", stage_layer_counts=()
          )
        layer = nnx.merge(graphdef.layer_defs[0], params["layer0"], graphdef.layer_rests[0])
        for sharding in (layer.activation_sharding, layer.mlp_sharding):
          self.assertEqual(None if sharding is None else sharding.spec, spec)

  def test_output_head_mirrors_lm_head_weight_grad_in_kernel_order(self):
    """The output head's projection takes MaxText's lm_head_weight_grad_in_kernel_order, which MaxText turns on under
    shard_mode=explicit: its dot then runs in MaxText's auto-axes region (linears._dot_general_in_auto_axes), where the
    kernel's gradient comes out in its stored order. The head follows the setting, not the shard mode: set off under
    explicit, the dot runs outside the region; set on under auto, where MaxText's own head ignores it, so does this."""
    small = {"num_layers": 2, "num_stages": 1, "max_target_length": 8, "emb_dim": 64, "mlp_dim": 128, "vocab_size": 128}
    for shard_mode, overrides, kernel_order, in_region in (
        ("auto", (), False, False),
        ("explicit", (), True, True),
        ("explicit", ("lm_head_weight_grad_in_kernel_order=false",), False, False),
        ("auto", ("lm_head_weight_grad_in_kernel_order=true",), True, False),
    ):
      with self.subTest(shard_mode=shard_mode, overrides=overrides):
        h = hp.Hparams(model_name="simple", shard_mode=shard_mode, maxtext_overrides=overrides, **small)
        cfg, _, graphdef, params = build(h, cpu_devices(1))
        self.assertIs(cfg.lm_head_weight_grad_in_kernel_order, kernel_order)
        head = nnx.merge(graphdef.unembed_def, params["unembed"], graphdef.unembed_rest)
        self.assertIsInstance(head, models.OutputHead)
        self.assertIs(head.logits_dense.weight_grad_in_kernel_order, kernel_order)
        self.assertEqual(self.kernels_in_auto_axes_region(graphdef, params), [(64, 128)] if in_region else [])

  def kernels_in_auto_axes_region(self, graphdef, params):
    """The shapes of the kernels whose dots the output head runs in linears._dot_general_in_auto_axes, tracing it on
    a [2, 8, 64] input under the stage mesh."""
    real_dot = linears._dot_general_in_auto_axes  # pylint: disable=protected-access
    kernels = []

    def dot_in_region(inputs, kernel, *args, **kwargs):
      kernels.append(kernel.shape)
      return real_dot(inputs, kernel, *args, **kwargs)

    def run_head(head_params, hidden_states):
      return nnx.merge(graphdef.unembed_def, head_params, graphdef.unembed_rest)(hidden_states)

    with mock.patch.object(linears, "_dot_general_in_auto_axes", dot_in_region), jax.set_mesh(graphdef.mesh):
      logits = jax.eval_shape(run_head, params["unembed"], jax.ShapeDtypeStruct((2, 8, 64), jnp.float32))
    self.assertEqual(logits.shape, (2, 8, 128))
    return kernels


if __name__ == "__main__":
  unittest.main()
