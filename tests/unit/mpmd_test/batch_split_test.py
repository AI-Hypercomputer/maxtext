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

"""Tests for the MPMD pipeline's adapter to MaxText's DeepSeek batch-split layer (batch_split.py) on CPU devices.

MaxText's batch-split layer runs Splash attention, a Pallas TPU kernel that neither runs nor lowers on CPU, so no test
here runs it. They check what is around it: which layers run it, the parameters a layer hands it and the layout it takes
them in, the mesh it builds its shardings on, and the refusals that come before any kernel.
"""

import contextlib
import functools
import re
import unittest
from unittest import mock

from flax import nnx
import jax
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import DecoderBlockType
from maxtext.models import deepseek_batchsplit

from maxtext.experimental.mpmd.partir import batch_split
from maxtext.experimental.mpmd.partir import config as config_lib
from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import mesh_utils
from maxtext.experimental.mpmd.partir import models


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


def deepseek3_tiny(**kw):
  """deepseek3-tiny under --batch_split, on one stage of data=1 x fsdp=2 x expert=2 CPU devices (the 4 MaxText's CPU
  tests run with): layer0 dense, layer1-3 MoE.

  Its YAML leaves off the node-limited routing MaxText's batch-split layer always computes (batch_split.check_config),
  hence the routing groups.
  """
  kw.setdefault("batch_split", True)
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
      **kw,
  )


def build(hparams):
  """The graphdef and parameters `runner.build` would make for `hparams`' MPMD step, on stage 0's mesh, without Shardy:
  under --shard_mode=explicit built under the logical axis rules the step runs the layers under
  (models.build_context)."""
  cfg = config_lib.build_maxtext_config(hparams)
  topology = mesh_utils.create_stage_meshes(
      cpu_devices(hparams.num_stages * hparams.fsdp * hparams.expert),
      hparams.num_stages,
      hparams.fsdp,
      hparams.expert,
      batch_split=hparams.batch_split,
      explicit=hparams.shard_mode == "explicit",
  )
  microbatch_rows = int(cfg.per_device_batch_size * topology.devices_per_stage) // hparams.num_microbatches
  with models.build_context(cfg, topology.meshes["m0"], microbatch_rows):
    return models.PipelinedTransformer.init_split(
        config=cfg,
        mesh=topology.meshes["m0"],
        rngs=nnx.Rngs(hparams.seed),
        remat_policy=hparams.mpmd_remat_policy,
        stage_layer_counts=hparams.stage_layer_counts,
    )


@functools.cache
def model(shard_mode="auto"):
  """deepseek3_tiny(shard_mode=shard_mode)'s graphdef and parameters, built once: no test changes them."""
  return build(deepseek3_tiny(shard_mode=shard_mode))


def layer_weights(layer_index):
  """batch_split.layer_weights of decoder layer `layer_index` of model(), as models.forward hands it to the layer."""
  graphdef, params = model()
  name = mesh_utils.layer_name(layer_index)
  return batch_split.layer_weights(
      nnx.merge(graphdef.layer_defs[layer_index], params[name], graphdef.layer_rests[layer_index])
  )


def batch_split_mesh():
  """The stage mesh of deepseek3_tiny(): data=1 x fsdp=2 x expert=2 CPU devices."""
  return mesh_utils.create_stage_meshes(cpu_devices(4), 1, 2, 2, batch_split=True).meshes["m0"]


class EnabledTest(unittest.TestCase):

  def test_follows_use_batch_split_schedule(self):
    """--batch_split turns on MaxText's use_batch_split_schedule, the key enabled reads; a config without it is off."""
    on = config_lib.build_maxtext_config(deepseek3_tiny())
    off = config_lib.build_maxtext_config(deepseek3_tiny(batch_split=False))
    self.assertTrue(batch_split.enabled(on))
    self.assertFalse(batch_split.enabled(off))
    self.assertFalse(batch_split.enabled(object()))


class IsBatchSplitLayerTest(unittest.TestCase):

  def test_only_the_moe_layers_of_a_deepseek_model(self):
    """The first first_num_dense_layers layers are dense and keep MaxText's own layer; so does every layer with the
    schedule off, or of a decoder block other than DeepSeek's."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())

    def batch_split_layers(config):
      return [batch_split.is_batch_split_layer(config, layer_index) for layer_index in range(4)]

    self.assertEqual(batch_split_layers(cfg), [False, True, True, True])
    self.assertEqual(batch_split_layers(cfg.replace(first_num_dense_layers=2)), [False, False, True, True])
    self.assertEqual(batch_split_layers(cfg.replace(first_num_dense_layers=0)), [True] * 4)
    self.assertEqual(batch_split_layers(config_lib.build_maxtext_config(deepseek3_tiny(batch_split=False))), [False] * 4)
    self.assertEqual(batch_split_layers(cfg.replace(decoder_block=DecoderBlockType.MIXTRAL)), [False] * 4)


class UnitNamesTest(unittest.TestCase):

  def test_the_named_computations_of_the_batch_split_layers(self):
    """The layer<i> units of the layers is_batch_split_layer picks, as a frozenset: deepseek3-tiny's MoE layers, the
    units of the model that hold a MoE block; none with the schedule off or another decoder block."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())
    names = batch_split.unit_names(cfg)
    self.assertIsInstance(names, frozenset)
    self.assertEqual(names, {"layer1", "layer2", "layer3"})
    _, params = model()
    self.assertEqual(names, {name for name, unit in params.items() if "DeepSeekMoeBlock_0" in unit})
    self.assertEqual(batch_split.unit_names(cfg.replace(first_num_dense_layers=3)), {"layer3"})
    self.assertEqual(batch_split.unit_names(cfg.replace(first_num_dense_layers=0)), {f"layer{i}" for i in range(4)})
    self.assertEqual(batch_split.unit_names(cfg.replace(num_decoder_layers=6)), {f"layer{i}" for i in range(1, 6)})
    self.assertEqual(batch_split.unit_names(config_lib.build_maxtext_config(deepseek3_tiny(batch_split=False))), set())
    self.assertEqual(batch_split.unit_names(cfg.replace(decoder_block=DecoderBlockType.MIXTRAL)), set())


class CheckLayerParamsTest(unittest.TestCase):
  """check_layer_params: a layer hands MaxText's batch-split layer exactly WEIGHT_SPECS's parameters."""

  def test_a_deepseek_moe_layer_passes(self):
    """Each MoE layer of deepseek3-tiny: its parameters, and the routing bias that layer_weights adds from its rest
    (a moe.MoEBiasVar, which the trained parameters leave out)."""
    _, params = model()
    for layer_index in (1, 2, 3):
      name = mesh_utils.layer_name(layer_index)
      with self.subTest(layer=name):
        self.assertEqual(set(nnx.to_pure_dict(params[name])["DeepSeekMoeBlock_0"]["MoeBlock_0"]["gate"]), {"kernel"})
        weights = layer_weights(layer_index)
        self.assertEqual(weights["DeepSeekMoeBlock_0"]["MoeBlock_0"]["gate"]["bias"].shape, (16,))
        batch_split.check_layer_params(weights, name)

  def test_names_a_parameter_the_layer_would_not_train(self):
    """A parameter the batch-split layer does not read would get no gradient: the check names it."""
    weights = layer_weights(1)
    weights["self_attention"]["wq_c"] = {"kernel": jnp.zeros((2, 2))}
    message = "layer1: MaxText's batch-split layer reads exactly 17 parameters; this layer also has"
    with self.assertRaisesRegex(ValueError, re.escape(f"{message} ['self_attention']['wq_c']['kernel'].")):
      batch_split.check_layer_params(weights, "layer1")

  def test_names_a_parameter_the_layer_lacks(self):
    """Without the routing bias, which layer_weights adds from the layer's rest, the layer cannot route: it is named."""
    weights = layer_weights(2)
    del weights["DeepSeekMoeBlock_0"]["MoeBlock_0"]["gate"]["bias"]
    with self.assertRaisesRegex(
        ValueError, re.escape("this layer lacks ['DeepSeekMoeBlock_0']['MoeBlock_0']['gate']['bias'].")
    ):
      batch_split.check_layer_params(weights, "layer2")

  def test_refuses_the_dense_layer(self):
    """layer0 has an MLP the batch-split layer would not train, and lacks the MoE block it reads: both are named."""
    with self.assertRaisesRegex(
        ValueError,
        re.escape("layer0: MaxText's batch-split layer reads exactly 17 parameters; this layer also has ['mlp']['wi_0']")
        + r".* and lacks \['DeepSeekMoeBlock_0'\]",
    ):
      batch_split.check_layer_params(layer_weights(0), "layer0")


class ExplicitMeshTest(unittest.TestCase):

  def test_every_axis_explicit_on_the_same_devices(self):
    """The mesh batch_split_layer builds its shardings on: the stage mesh's devices, in order, and its axis names, with
    every axis Explicit. The stage mesh itself stays Auto, as the rest of the stage runs. On stage 1 of 2 stages of
    expert=2 (not the first devices), and on a stage of fsdp=2 x expert=2 (two axes to keep in order)."""
    devices = cpu_devices(4)
    for mesh, shape, stage_devices in (
        (mesh_utils.create_stage_meshes(devices, 2, 1, 2, batch_split=True).meshes["m1"], (1, 1, 2), devices[2:]),
        (batch_split_mesh(), (1, 2, 2), devices),
    ):
      with self.subTest(shape=shape):
        explicit = batch_split.explicit_mesh(mesh)
        self.assertEqual(explicit.axis_names, ("data", "fsdp", "expert"))
        self.assertEqual(explicit.axis_types, (AxisType.Explicit,) * 3)
        self.assertEqual(explicit.devices.shape, shape)
        self.assertEqual([d.id for d in explicit.devices.flat], [d.id for d in mesh.devices.flat])
        self.assertEqual([d.id for d in mesh.devices.flat], [d.id for d in stage_devices])
        self.assertEqual(mesh.axis_types, (AxisType.Auto,) * 3)


class ApplyLayerTest(unittest.TestCase):

  def test_refuses_a_mesh_without_the_batch_split_axes(self):
    """A stage mesh built without --batch_split lacks data (and expert, without --expert): apply_layer names the
    missing axes first, before it looks at the devices or reaches MaxText's layer."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())
    hidden_states = jnp.zeros((8, 16, 128), jnp.float32)
    for mesh, missing in (
        (mesh_utils.create_stage_meshes(cpu_devices(4), 1, 2, 2).meshes["m0"], ["data"]),
        (mesh_utils.create_stage_meshes(cpu_devices(4), 2).meshes["m0"], ["data", "expert"]),
    ):
      with self.subTest(axes=mesh.axis_names):
        message = f"The batch-split layer needs mesh axes ('data', 'fsdp', 'expert'); {mesh.axis_names} lacks {missing}."
        with self.assertRaisesRegex(ValueError, re.escape(message)):
          batch_split.apply_layer(cfg, mesh, {}, hidden_states, None)

  def test_refuses_a_single_device_mesh(self):
    """MaxText's batch-split layer does not run on one device (SINGLE_DEVICE_LIMITATION), which a mesh of the three
    batch-split axes, all of size 1, still is: apply_layer refuses it after naming missing axes and before it looks at
    the platform, so on a CPU device it says that, not that the device is no TPU; MaxText's layer is never reached."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())
    hidden_states = jnp.zeros((8, 16, 128), jnp.float32)
    device = np.asarray(cpu_devices(1))
    with mock.patch.object(deepseek_batchsplit, "batch_split_layer") as layer:
      with self.assertRaisesRegex(ValueError, f"^{re.escape(batch_split.SINGLE_DEVICE_LIMITATION)}\\.$"):
        batch_split.apply_layer(cfg, Mesh(device.reshape(1, 1, 1), batch_split.MESH_AXES), {}, hidden_states, None)
      with self.assertRaisesRegex(ValueError, re.escape("('fsdp',) lacks ['data', 'expert']")):
        batch_split.apply_layer(cfg, Mesh(device, ("fsdp",)), {}, hidden_states, None)
    layer.assert_not_called()

  def test_refuses_devices_other_than_tpus(self):
    """MaxText's batch-split layer runs Splash attention, a TPU kernel: on a batch-split stage mesh of CPU devices,
    apply_layer says so, and how to lower it against TPU devices instead, before it reaches the layer."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())
    with self.assertRaisesRegex(
        ValueError, re.escape("whose Splash attention is a TPU kernel: it neither runs nor lowers on cpu devices.")
    ):
      batch_split.apply_layer(cfg, batch_split_mesh(), {}, jnp.zeros((8, 16, 128), jnp.float32), None)

  def run_layer(self, graphdef, params, positions):
    """apply_layer on layer1 of a model's `graphdef` and `params`, as models.forward calls it, with stand-ins for
    check_mesh and MaxText's batch_split_layer, whose Splash attention does not lower on CPU.

    The layer's trained parameters come in replicated, not in WEIGHT_SPECS' layout; its routing bias from the layer's
    rest, on one device. The hidden states (and `positions`, unless None) come in with their batch over fsdp x expert,
    as MaxText's layers lay it out, without the size-1 data axis. The stand-in returns the hidden states doubled,
    typed as MaxText's batch_split_layer types its output: with that axis.

    Returns:
      (the stage mesh, the hidden states, apply_layer's output, the meshes check_mesh was given, the axes and
      in_sharding of each explicit-sharding island, and for each call of the stand-in, the types of what it was given
      and its keyword arguments).
    """
    mesh = graphdef.mesh
    batch_sharding = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
    hidden_states = jax.device_put(
        np.linspace(-1, 1, 8 * 16 * 128, dtype=np.float32).reshape((8, 16, 128)), batch_sharding
    )
    if positions is not None:
      positions = jax.device_put(positions, NamedSharding(mesh, P(("fsdp", "expert"), None)))
    checked, islands, calls = [], [], []
    real_explicit_axes = jax.sharding.explicit_axes

    def explicit_axes(fun, *, axes, in_sharding):
      islands.append((axes, in_sharding))
      return real_explicit_axes(fun, axes=axes, in_sharding=in_sharding)

    def batch_split_layer(inputs, weights, token_positions, **kwargs):
      calls.append(
          {
              "inputs": jax.typeof(inputs),
              "weights": jax.tree.map(lambda w: jax.typeof(w).sharding, weights),
              "positions": jax.typeof(token_positions),
              **kwargs,
          }
      )
      return jax.reshard(2 * inputs, NamedSharding(kwargs["mesh"], batch_split.ACTIVATION_SPEC))

    def apply(layer_params, inputs, token_positions):
      module = nnx.merge(graphdef.layer_defs[1], layer_params, graphdef.layer_rests[1])
      weights = batch_split.layer_weights(module)
      return batch_split.apply_layer(graphdef.config, mesh, weights, inputs, token_positions)

    replicated = jax.device_put(params["layer1"], NamedSharding(mesh, P()))
    with (
        mock.patch.object(batch_split, "check_mesh", checked.append),
        mock.patch.object(jax.sharding, "explicit_axes", explicit_axes),
        mock.patch.object(deepseek_batchsplit, "batch_split_layer", batch_split_layer),
        jax.set_mesh(mesh) if mesh_utils.is_explicit_mesh(mesh) else contextlib.nullcontext(),
    ):
      outputs = jax.jit(apply)(replicated, hidden_states, positions)
    return mesh, hidden_states, outputs, checked, islands, calls

  def assert_typed_as_the_layer_takes_them(self, call, layer_mesh):
    """The weights, positions and keyword arguments of `call`, the stand-in's, as batch_split_layer takes them on
    `layer_mesh`: every weight laid out as WEIGHT_SPECS, the routing bias included, the positions as POSITION_SPEC, and
    the weights gathered again in the backward pass."""
    specs = jax.tree_util.tree_flatten_with_path(batch_split.WEIGHT_SPECS, is_leaf=lambda x: isinstance(x, P))[0]
    weights = jax.tree_util.tree_flatten_with_path(call["weights"])[0]
    self.assertEqual(
        {jax.tree_util.keystr(path): (sharding.mesh, sharding.spec) for path, sharding in weights},
        {jax.tree_util.keystr(path): (layer_mesh.abstract_mesh, spec) for path, spec in specs},
    )
    self.assertEqual(call["positions"].shape, (8, 16))
    self.assertEqual(
        (call["positions"].sharding.mesh, call["positions"].sharding.spec),
        (layer_mesh.abstract_mesh, batch_split.POSITION_SPEC),
    )
    self.assertEqual(call["mesh"], layer_mesh)
    self.assertEqual(call["mesh"].axis_types, (AxisType.Explicit,) * 3)
    self.assertIs(call["regather_weights_in_bwd"], True)

  def test_calls_the_layer_directly_under_explicit_sharding(self):
    """Under --shard_mode=explicit the stage already runs with Explicit axes: apply_layer calls MaxText's
    batch_split_layer directly, on the stage mesh, without an explicit-sharding island: with the weights resharded to
    WEIGHT_SPECS (which also types the routing bias, untyped on one device in the layer's rest), the positions, given
    or not, to POSITION_SPEC, and the hidden states as they come. It hands the layer's output back in the hidden
    states' type, which drops the size-1 data axis the layer's output names."""
    graphdef, params = model("explicit")
    for given in (np.tile(np.arange(16, dtype=np.int32), (8, 1)), None):
      with self.subTest(positions="given" if given is not None else None):
        mesh, hidden_states, outputs, checked, islands, calls = self.run_layer(graphdef, params, given)
        self.assertTrue(mesh_utils.is_explicit_mesh(mesh))
        self.assertEqual((checked, islands), ([mesh], []))
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertIs(call["cfg"], graphdef.config)
        self.assertEqual(call["inputs"], jax.typeof(hidden_states))
        self.assert_typed_as_the_layer_takes_them(call, mesh)
        self.assertEqual(jax.typeof(outputs), jax.typeof(hidden_states))
        self.assertEqual(outputs.sharding, hidden_states.sharding)
        np.testing.assert_array_equal(outputs, 2 * np.asarray(hidden_states))

  def test_runs_the_layer_as_an_explicit_island_under_auto_sharding(self):
    """Under --shard_mode=auto apply_layer runs MaxText's batch_split_layer as an explicit-sharding island instead: on
    the stage mesh made Explicit (explicit_mesh), its weights, positions and hidden states typed as the island takes
    them (WEIGHT_SPECS, POSITION_SPEC, ACTIVATION_SPEC), and its output handed back to the Auto stage untyped, as the
    hidden states came."""
    graphdef, params = model()
    mesh, hidden_states, outputs, checked, islands, calls = self.run_layer(
        graphdef, params, np.tile(np.arange(16, dtype=np.int32), (8, 1))
    )
    self.assertFalse(mesh_utils.is_explicit_mesh(mesh))
    self.assertEqual(checked, [mesh])
    self.assertEqual(
        islands,
        [(batch_split.MESH_AXES, (batch_split.WEIGHT_SPECS, batch_split.ACTIVATION_SPEC, batch_split.POSITION_SPEC))],
    )
    self.assertEqual(len(calls), 1)
    call = calls[0]
    island_mesh = batch_split.explicit_mesh(mesh)
    self.assertIs(call["cfg"], graphdef.config)
    self.assertEqual(
        (call["inputs"].sharding.mesh, call["inputs"].sharding.spec),
        (island_mesh.abstract_mesh, batch_split.ACTIVATION_SPEC),
    )
    self.assert_typed_as_the_layer_takes_them(call, island_mesh)
    self.assertEqual(jax.typeof(outputs), jax.typeof(hidden_states))
    np.testing.assert_array_equal(outputs, 2 * np.asarray(hidden_states))


class CheckDivisibleTest(unittest.TestCase):
  """check_divisible: the stage mesh's axes divide every dimension WEIGHT_SPECS shards over them."""

  def test_deepseek3_tiny_divides_over_its_stage_mesh(self):
    """deepseek3-tiny's MoE layer on its data=1 x fsdp=2 x expert=2 stage: every sharded dimension divides."""
    batch_split.check_divisible(layer_weights(1), batch_split_mesh())

  def test_names_each_dimension_the_mesh_does_not_divide(self):
    """deepseek3-tiny's 16 experts on 3 expert shards (and 1 FSDP shard): the routed experts' expert dimension, and
    nothing else; a kv_lora_rank of 15 on 2 FSDP shards: the dimension of wkv_b it sizes, not wkv_b's other dimensions
    nor any other weight's."""
    experts = "; ".join(
        f"['DeepSeekMoeBlock_0']['MoeBlock_0']['{name}'] dimension 0 (16) over ('expert',) (3)"
        for name in ("wi_0", "wi_1", "wo")
    )
    odd_lora = layer_weights(1)
    odd_lora["self_attention"]["wkv_b"]["kernel"] = jax.ShapeDtypeStruct((15, 4, 256), jnp.float32)
    for weights, mesh, undivided in (
        (
            layer_weights(1),
            mesh_utils.create_stage_meshes(cpu_devices(3), 1, 1, 3, batch_split=True).meshes["m0"],
            experts,
        ),
        (odd_lora, batch_split_mesh(), "['self_attention']['wkv_b']['kernel'] dimension 0 (15) over ('fsdp',) (2)"),
    ):
      with self.subTest(mesh=dict(mesh.shape)):
        with self.assertRaisesRegex(ValueError, re.escape(f"do not divide: {undivided}.")):
          batch_split.check_divisible(weights, mesh)


class WeightSpecsTest(unittest.TestCase):

  def test_maxtexts_layer_gathers_the_weights_from_that_layout(self):
    """WEIGHT_SPECS, the island's in_sharding of the weights, is the layout MaxText's batch-split layer all-gathers
    them from: under Explicit axes, the shard_map of deepseek_batchsplit.gather_weights refuses weights laid out
    otherwise. Unlike the rest of the layer it is collectives only, so it traces on CPU."""
    cfg = config_lib.build_maxtext_config(deepseek3_tiny())
    mesh = batch_split_mesh()

    def gather(weights):
      fetched = deepseek_batchsplit.fetch_weights(weights, cfg.dtype)
      return deepseek_batchsplit.gather_weights(fetched, batch_split.explicit_mesh(mesh))

    island = jax.sharding.explicit_axes(gather, axes=batch_split.MESH_AXES, in_sharding=(batch_split.WEIGHT_SPECS,))
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
      jaxpr = jax.make_jaxpr(island)(layer_weights(1))
    (shard_map,) = [eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "shard_map"]
    self.assertEqual(len(shard_map.invars), len(jax.tree.leaves(batch_split.WEIGHT_SPECS)))  # every weight


if __name__ == "__main__":
  unittest.main()
