# Copyright 2023–2026 Google LLC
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

"""Tests for `WanSharding` (the yml-rule-table sharding of the Wan transformer, VAE and text encoder) and helpers.

The strategies are built from the rule tables in wan2.1-t2v-14b.yml. The equivalence tests build tiny Wan models with
recording strategies (from the yml tables) and check that every logical-axis tuple the models resolve (weights and
activations) gives the spec Flax gives from the pre-migration tables, and that the models still resolve every tuple
they used.
"""

import dataclasses
import unittest

from absl.testing import parameterized
import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.m3.core.sharding import TensorType
from maxtext.m3.models.wan import utils_wan
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWan, AutoencoderKLWanCache
from maxtext.m3.models.wan.text_encoder_wan import UMT5EncoderModel, check_tensor_parallel_divides
from maxtext.m3.models.wan.transformer_wan import WanModel
from maxtext.m3.models.wan.utils_wan import VAE_MESH_AXES, WAN_MESH_AXES, WanSharding

# pylint: enable=wrong-import-position

# The pre-migration tables (wan2.1-t2v-14b.yml at 35d9a94d0), the Flax reference for the strategies built from today's
# yml tables (which list the same rules, plus explicit nulls for the axes Flax left unmapped).
_TP = ("data", "fsdp", "context", "tensor")
_LEGACY_RULES = {
    "transformer": (
        ("batch", ("data", "fsdp")),
        ("activation_batch", ("data", "fsdp")),
        ("activation_self_attn_heads", ("context", "tensor")),
        ("activation_cross_attn_q_length", ("context", "tensor")),
        ("activation_length", "context"),
        ("activation_heads", "tensor"),
        ("mlp", "tensor"),
        ("embed", ("context", "fsdp")),
        ("heads", "tensor"),
        ("norm", "tensor"),
        ("conv_batch", ("data", "context", "fsdp")),
        ("out_channels", "tensor"),
        ("conv_out", "context"),
        ("layers_per_stage", None),
    ),
    "vae": (
        ("activation_batch", "redundant"),
        ("activation_length", "vae_spatial"),
        ("activation_heads", None),
        ("activation_kv_length", None),
        ("embed", None),
        ("heads", None),
        ("norm", None),
        ("conv_batch", "redundant"),
        ("out_channels", "vae_spatial"),
        ("conv_out", "vae_spatial"),
        ("conv_in", "vae_spatial"),
    ),
    "text_encoder": (
        ("vocab", _TP),
        ("heads", _TP),
        ("mlp", _TP),
        ("activation_heads", _TP),
        ("activation_mlp", _TP),
        ("embed", None),
        ("norm", None),
        ("activation_batch", None),
        ("activation_length", None),
        ("activation_embed", None),
    ),
}
# The legacy `logical_axis_rules` override the training scripts passed for the Ulysses / ring kernels (q / kv sequence
# on `context`), the Flax reference for `_ULYSSES_RULES`.
_LEGACY_ULYSSES_RULES = (
    ("activation_self_attn_heads", None),
    ("activation_self_attn_q_length", "context"),
    ("activation_self_attn_kv_length", "context"),
    ("activation_cross_attn_heads", None),
    ("activation_cross_attn_q_length", "context"),
    ("activation_cross_attn_kv_length", "context"),
    ("batch", ("data", "fsdp")),
    ("activation_batch", ("data", "fsdp")),
    ("activation_length", "context"),
    ("activation_kv_length", "context"),
    ("activation_heads", "tensor"),
    ("mlp", "tensor"),
    ("embed", ("context", "fsdp")),
    ("heads", "tensor"),
    ("norm", "tensor"),
    ("conv_batch", ("data", "context", "fsdp")),
    ("out_channels", "tensor"),
    ("conv_out", "context"),
    ("layers_per_stage", None),
)
# The same override as a strict table: every logical axis the transformer uses must be listed, so it adds the two the
# legacy override left to Flax's "unmapped -> replicated" (`activation_kv`, `activation_embed`).
_ULYSSES_RULES = tuple(rule for rule in _LEGACY_ULYSSES_RULES if rule[0] != "layers_per_stage") + (
    ("activation_kv", None),
    ("activation_embed", None),
)

# Per component: the yml rule-table key and the mesh axes.
_COMPONENTS = {
    "transformer": ("logical_axis_rules", WAN_MESH_AXES),
    "vae": ("vae_logical_axis_rules", VAE_MESH_AXES),
    "text_encoder": ("text_encoder_logical_axis_rules", WAN_MESH_AXES),
}


def _yml(component):
  """The `component`'s `WanSharding`, built from its rule table in the bundled wan2.1-t2v-14b.yml."""
  key, mesh_axes = _COMPONENTS[component]
  return WanSharding.from_rules(utils_wan.yml_rules(key), mesh_axes)


# Every logical-axis tuple the models resolved under the legacy tables (recorded from the pre-migration models; the
# scanned transformer's `layers_per_stage` prefix is gone -- see `test_scanned_params_keep_layer_dim_unsharded`). The
# legacy ("batch", None, None, None, None) model-input constraint is not here: it never took effect (a no-op
# `with_logical_constraint` under `with mesh:`), so the migrated transformer drops it.
_TRANSFORMER_AXES = {
    ("activation_batch", "activation_length", "activation_heads"),
    ("activation_batch", "activation_length", "activation_kv"),
    ("embed", "heads"),
    ("embed", "mlp"),
    ("embed", None),
    ("embed",),
    ("heads", "embed"),
    ("heads",),
    ("mlp", "embed"),
    ("mlp",),
    ("norm",),
    (None, None, None, None, "conv_out"),
}
# The attention kernels' q / kv / mask specs.
_FLASH_AXES = {
    ("activation_batch", "activation_self_attn_heads", "activation_self_attn_q_length", "activation_kv"),
    ("activation_batch", "activation_self_attn_heads", "activation_self_attn_kv_length", "activation_kv"),
    ("activation_batch", "activation_self_attn_kv_length"),
    ("activation_batch", "activation_cross_attn_heads", "activation_cross_attn_q_length", "activation_kv"),
}
# Cross attention under the flash kernels keeps the (short) text KV local...
_LOCAL_CROSS_KV_AXES = {
    ("activation_batch", "activation_cross_attn_heads", None, "activation_kv"),
    ("activation_batch", None),
}
# ...and under the others shards it like self attention's.
_SHARDED_CROSS_KV_AXES = {
    ("activation_batch", "activation_cross_attn_heads", "activation_cross_attn_kv_length", "activation_kv"),
    ("activation_batch", "activation_cross_attn_kv_length"),
}
_TEXT_ENCODER_AXES = {
    ("activation_batch", "activation_length", "activation_embed"),
    ("activation_batch", "activation_length", "activation_heads", None),
    ("activation_batch", "activation_length", "activation_mlp"),
    ("embed", "heads"),
    ("embed", "mlp"),
    ("heads", "embed"),
    ("mlp", "embed"),
    ("norm",),
    ("vocab", "embed"),
    (None, "heads"),
}
# The legacy causal-conv kernel axes (None, None, None, None, "vae_spatial") named a mesh axis, not a logical one, so
# Flax left it replicated; the strategy spells that as all-None axes.
_VAE_AXES = {
    (None, None, "conv_in", None),
    (None, None, None, "conv_out"),
    (None, None, None, None, None),
    ("activation_batch", None, None, "activation_length", None),
}

_TRANSFORMER_CONFIG = {
    "patch_size": (1, 2, 2),
    "num_attention_heads": 4,
    "attention_head_dim": 8,
    "in_channels": 4,
    "out_channels": 4,
    "text_dim": 16,
    "freq_dim": 16,
    "ffn_dim": 32,
    "num_layers": 2,
    "rope_max_seq_len": 32,
}
_I2V_CONFIG = {"image_dim": 8, "added_kv_proj_dim": 32, "image_seq_len": 4}
_VAE_CONFIG = {
    "base_dim": 8,
    "z_dim": 4,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 1,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "latents_mean": [0.0] * 4,  # one per z_dim channel
    "latents_std": [1.0] * 4,
}
_UMT5_CONFIG = {
    "vocab_size": 64,
    "d_model": 16,
    "d_kv": 4,
    "d_ff": 24,
    "num_layers": 2,
    "num_heads": 2,
    "relative_attention_num_buckets": 8,
    "relative_attention_max_distance": 16,
}

# (component, strategy, logical axes, resolved spec) of every resolution by a `_recording` strategy.
_CALLS = []


def _recording(component, rules=None):
  """The `component`'s `WanSharding` (default: its yml table) that appends every resolution to `_CALLS`."""
  key, mesh_axes = _COMPONENTS[component]

  @dataclasses.dataclass(frozen=True)
  class Recording(WanSharding):

    def __call__(self, tensor_name, axes, tensor_type=TensorType.WEIGHT):
      spec = super().__call__(tensor_name, axes, tensor_type)
      _CALLS.append((component, self, tuple(axes), spec))
      return spec

  return Recording.from_rules(utils_wan.yml_rules(key) if rules is None else rules, mesh_axes)


def _legacy_rules(component, strategy):
  if component == "transformer" and strategy.rules == _ULYSSES_RULES:
    return _LEGACY_ULYSSES_RULES
  return _LEGACY_RULES[component]


def _canonical(spec):
  """A spec as a tuple of mesh-axis tuples (None for replicated dims), so "x", ("x",) and () / None compare equal."""
  out = []
  for entry in spec:
    if entry is None or entry == ():
      out.append(None)
    else:
      out.append((entry,) if isinstance(entry, str) else tuple(entry))
  return tuple(out)


def _mesh(axis_names):
  return jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axis_names)), axis_names)


def _param_specs(model):
  specs = nnx.get_partition_spec(nnx.state(model, nnx.Param))
  return jax.tree_util.tree_leaves_with_path(specs, is_leaf=lambda x: isinstance(x, P))


class WanShardingEquivalenceTest(parameterized.TestCase):
  """Every resolution matches Flax's on the legacy tables, and the models resolve every tuple they used to."""

  def setUp(self):
    super().setUp()
    _CALLS.clear()

  def _check_calls(self, expected_axes):
    self.assertNotEmpty(_CALLS)
    for component, strategy, axes, spec in _CALLS:
      reference = nn.logical_to_mesh_axes(axes, _legacy_rules(component, strategy))
      self.assertEqual(_canonical(spec), _canonical(reference), f"{component}{axes}")
    recorded = {axes for _, _, axes, _ in _CALLS}
    self.assertEmpty(expected_axes - recorded, "logical-axis tuples the legacy models used but the new ones do not")

  @parameterized.named_parameters(
      ("t2v_unscanned", {"scan_layers": False}),
      ("t2v_scanned", {"scan_layers": True}),
      ("i2v", {"scan_layers": False, **_I2V_CONFIG}),
  )
  def test_transformer(self, extra):
    with jax.set_mesh(_mesh(WAN_MESH_AXES)):
      model = WanModel(
          rngs=nnx.Rngs(0), attention="dot_product", sharding=_recording("transformer"), **_TRANSFORMER_CONFIG, **extra
      )
      image = jnp.zeros((2, 4, 8)) if "image_dim" in extra else None
      model(jnp.zeros((2, 4, 2, 8, 8)), jnp.array([1.0, 2.0]), jnp.zeros((2, 8, 16)), encoder_hidden_states_image=image)
    self._check_calls(_TRANSFORMER_AXES)

  @parameterized.parameters(
      ("flash", False, _LOCAL_CROSS_KV_AXES),
      ("flash", True, _LOCAL_CROSS_KV_AXES),
      ("dot_product", False, _SHARDED_CROSS_KV_AXES),
  )
  def test_transformer_flash_kernel_specs(self, attention, ulysses_rules, cross_kv_axes):
    # The kernel specs are resolved at construction, so this needs no TPU.
    strategy = _recording("transformer", _ULYSSES_RULES if ulysses_rules else None)
    with jax.set_mesh(_mesh(WAN_MESH_AXES)):
      WanModel(rngs=nnx.Rngs(0), attention=attention, sharding=strategy, **_TRANSFORMER_CONFIG)
    self._check_calls(_FLASH_AXES | cross_kv_axes)

  def test_scanned_params_keep_layer_dim_unsharded(self):
    with jax.set_mesh(_mesh(WAN_MESH_AXES)):
      model = WanModel(rngs=nnx.Rngs(0), attention="dot_product", sharding=_yml("transformer"), **_TRANSFORMER_CONFIG)
    block_specs = [(path, spec) for path, spec in _param_specs(model) if "blocks" in jax.tree_util.keystr(path)]
    self.assertNotEmpty(block_specs)
    sharded = 0
    for path, spec in block_specs:
      if len(spec):
        self.assertIsNone(spec[0], jax.tree_util.keystr(path))
        sharded += any(entry is not None for entry in spec)
    self.assertGreater(sharded, 0)

  def test_vae(self):
    with jax.set_mesh(_mesh(VAE_MESH_AXES)):
      vae = AutoencoderKLWan(rngs=nnx.Rngs(0), sharding=_recording("vae"), **_VAE_CONFIG)
      video = jnp.zeros((1, 3, 5, 16, 16))
      latents = vae.encode(video, AutoencoderKLWanCache(vae)).latent_dist.mode()
      vae.decode(latents, AutoencoderKLWanCache(vae))
    self._check_calls(_VAE_AXES)

  def test_text_encoder(self):
    with jax.set_mesh(_mesh(WAN_MESH_AXES)):
      encoder = UMT5EncoderModel(rngs=nnx.Rngs(0), sharding=_recording("text_encoder"), **_UMT5_CONFIG)
      encoder(jnp.ones((2, 8), jnp.int32), jnp.ones((2, 8), jnp.int32))
    self._check_calls(_TEXT_ENCODER_AXES)


class WanShardingTest(parameterized.TestCase):

  def test_unknown_axis_raises(self):
    for component in _COMPONENTS:
      with self.assertRaises(KeyError):
        _yml(component)("w", ("not_an_axis",))

  def test_unknown_mesh_axis_raises(self):
    with self.assertRaisesRegex(ValueError, "unknown mesh axes"):
      WanSharding.from_rules([["embed", "context"]], VAE_MESH_AXES)("w", ("embed",))

  def test_duplicate_logical_axis_raises(self):
    with self.assertRaisesRegex(ValueError, "more than once"):
      WanSharding.from_rules([["embed", "fsdp"], ["embed", "context"]])

  def test_from_rules_normalizes_yml_entries(self):
    strategy = WanSharding.from_rules([["embed", ["context", "fsdp"]], ["heads", "tensor"], ["norm", None]])
    self.assertEqual(strategy.rules, (("embed", ("context", "fsdp")), ("heads", "tensor"), ("norm", None)))
    self.assertEqual(strategy("w", ("embed", "heads", "norm")), P(("context", "fsdp"), "tensor", None))

  def test_conflicting_axes_raise(self):
    with self.assertRaises(ValueError):
      _yml("transformer")("w", ("activation_length", "conv_out"))  # Both on `context`.

  def test_strategies_are_static_values(self):
    self.assertEqual(_yml("transformer"), _yml("transformer"))
    self.assertEqual(hash(_yml("text_encoder")), hash(_yml("text_encoder")))
    self.assertNotEqual(_yml("transformer"), WanSharding.from_rules(_ULYSSES_RULES))
    self.assertNotEqual(WanSharding.from_rules([], WAN_MESH_AXES), WanSharding.from_rules([], VAE_MESH_AXES))

  def test_legacy_ulysses_override_needs_the_missing_axes(self):
    # The pre-migration override relied on Flax replicating unlisted axes; the strict table must list them.
    model_kwargs = {"rngs": nnx.Rngs(0), "attention": "dot_product", **_TRANSFORMER_CONFIG}
    with jax.set_mesh(_mesh(WAN_MESH_AXES)):
      with self.assertRaises(KeyError):
        WanModel(sharding=WanSharding.from_rules(_LEGACY_ULYSSES_RULES), **model_kwargs)
      WanModel(sharding=WanSharding.from_rules(_ULYSSES_RULES), **model_kwargs)

  def test_text_encoder_tp_axes_from_table(self):
    strategy = WanSharding.from_rules([["embed", None], ["heads", ["tensor"]]])
    self.assertEqual(strategy("w", ("embed", "heads")), P(None, ("tensor",)))

  def test_text_encoder_tensor_parallel_divides(self):
    check_tensor_parallel_divides(_yml("text_encoder"), _mesh(WAN_MESH_AXES), 64)
    fake_mesh = type("FakeMesh", (), {"shape": {"data": 1, "fsdp": 2, "context": 3, "tensor": 1}})()
    with self.assertRaises(ValueError):
      check_tensor_parallel_divides(_yml("text_encoder"), fake_mesh, 64)
    check_tensor_parallel_divides(WanSharding.from_rules([["heads", ["fsdp"]]]), fake_mesh, 64)  # Without `context`.

  def test_none_sharding_helpers_are_no_ops(self):
    x = jnp.ones((2, 2))
    self.assertIs(utils_wan.constrain(None, x, "x", ("activation_batch", None)), x)
    self.assertEqual(utils_wan.param_metadata(None, "w", ("embed",)), {})
    self.assertEqual(
        utils_wan.param_metadata(_yml("transformer"), "w", ("embed",)), {"out_sharding": P(("context", "fsdp"))}
    )


if __name__ == "__main__":
  unittest.main()
