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

"""Unit tests for the direct MaxText-to-MaxText weight converter (CPU-only).

Covers the qwen3.5 hybrid layout: an inhomogeneous scanned block of
`inhomogeneous_layer_cycle_interval` distinct layers on the trainer side,
unrolled to one attribute per layer on the rollout side, with the rollout
pre-fusing MoE `wi_0`/`wi_1` into a padded `wi`.
"""

import os
import gc
import resource

# Must precede the first JAX import: the cross-mesh tests below need more than
# one CPU device, and the backend reads this only at initialization.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from unittest import mock
import types as pytypes  # pylint: disable=wrong-import-position
import unittest  # pylint: disable=wrong-import-position

import jax  # pylint: disable=wrong-import-position
import jax.numpy as jnp  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import pytest  # pylint: disable=wrong-import-position
from flax import nnx  # pylint: disable=wrong-import-position
from flax import traverse_util  # pylint: disable=wrong-import-position

from maxtext.common.common_types import get_weight_dtype
from maxtext.configs import pyconfig
from maxtext.integration.vllm import weight_converter
from maxtext.layers import quantizations
from maxtext.integration.vllm.weight_converter import (
    ConversionPlanError,
    MaxTextToMaxTextConverter,
    MoEFusedLayout,
    Rule,
    WeightConverter,
    MODEL_TO_CONVERSION_RULES,
    _compute_aligned_pspec,
    _group_plan,
    _pspec_mesh_shape,
    _to_pure_dict,
    _triggers_tpu_compact_tile_bitcast_bug,
)
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

pytestmark = pytest.mark.post_training

# Shrunk qwen3.5: 8 layers, cycle 4 -> 2 scanned blocks. Slots 0-2 are
# GatedDeltaNet, slot 3 is full attention, matching Qwen3_5DecoderLayer.
CYCLE = 4
NUM_LAYERS = 8
NUM_BLOCKS = NUM_LAYERS // CYCLE
SCAN_AXIS = 1
EMB = 8
EXPERTS = 4
MOE_DIM = 6


def _config(**overrides):
  """Returns a mock configuration object for tests."""
  cfg = pytypes.SimpleNamespace(
      num_decoder_layers=NUM_LAYERS,
      inhomogeneous_layer_cycle_interval=CYCLE,
      param_scan_axis=SCAN_AXIS,
      model_name="test_model",
      decoder_block="default",
      dtype="bfloat16",
      fp8_moe=False,
      rollout_fp8_moe=False,
      rollout_fp8_full=False,
      weight_block_size=None,
      kv_tp_size=1,
      moe_mlp_tp_size=1,
  )
  for key, value in overrides.items():
    setattr(cfg, key, value)
  return cfg


def _arr(*shape, offset=0):
  """Ramp of the given shape.

  `offset` shifts the whole ramp so two params of identical shape hold
  different values. Without it every cycle slot gets a byte-identical fixture
  and a test cannot tell "the converter mapped slot 1 correctly" apart from
  "the converter returned slot 0 twice".
  """
  size = int(np.prod(shape))
  return jnp.asarray((np.arange(size, dtype=np.float32) + float(offset)).reshape(shape))


def _scanned(*per_layer_shape, offset=0):
  """A trainer-side param with the scan dim inserted at `param_scan_axis`."""
  shape = list(per_layer_shape)
  shape.insert(SCAN_AXIS, NUM_BLOCKS)
  return _arr(*shape, offset=offset)


def _source_tree(fused_moe_on_target: bool):
  """Trainer state: scanned `layers.layer_{0..3}`, MoE always split."""
  layers = {}
  for slot in range(CYCLE):
    # Every slot gets its own value range, and gate/up differ within a slot, so
    # an incorrectly mapped slot or a swapped wi_0/wi_1 shows up as a value mismatch
    # rather than passing silently on identical fixtures.
    base = (slot + 1) * 1000
    block = {
        "input_layernorm": {"scale": _scanned(EMB, offset=base)},
        "moe_block": {
            "gate": {"kernel": _scanned(EMB, EXPERTS, offset=base + 100)},
            "wi_0": _scanned(EXPERTS, EMB, MOE_DIM, offset=base + 200),
            "wi_1": _scanned(EXPERTS, EMB, MOE_DIM, offset=base + 300),
            "wo": _scanned(EXPERTS, MOE_DIM, EMB, offset=base + 400),
        },
    }
    # Slot 3 is the full-attention layer; the others are linear (GDN).
    if slot == CYCLE - 1:
      block["self_attention"] = {"query": {"kernel": _scanned(EMB, 2, 4, offset=base + 500)}}
    else:
      block["linear_attention"] = {"conv": {"kernel": _scanned(EMB, 1, 4, offset=base + 500)}}
    layers[f"layer_{slot}"] = block
  del fused_moe_on_target
  return {
      "base": {
          "token_embedder": {"embedding": _arr(16, EMB)},
          "decoder": {"layers": layers, "decoder_norm": {"scale": _arr(EMB)}},
      }
  }


def _nested_source_tree(fused_moe_on_target: bool):
  """Trainer state in the nested-scan layout `Qwen3NextScannableBlock` produces."""
  legacy = _source_tree(fused_moe_on_target)["base"]["decoder"]["layers"]
  local_slots = [legacy[f"layer_{slot}"] for slot in range(CYCLE - 1)]
  tree = _source_tree(fused_moe_on_target)
  tree["base"]["decoder"]["layers"] = {
      "local_layers": jax.tree.map(lambda *slots: jnp.stack(slots, axis=SCAN_AXIS + 1), *local_slots),
      "global_layer": legacy[f"layer_{CYCLE - 1}"],
  }
  return tree


def _target_tree(moe_intermediate=MOE_DIM, fused=True, wo_intermediate=MOE_DIM):
  """Rollout state: unrolled `layers_{0..7}`, optionally fused MoE.

  `wo_intermediate` is separate from `moe_intermediate` because the rollout pads
  the two independently: `wi`'s padded dim is doubled by the gate/up fusion,
  `wo`'s is not.
  """
  decoder = {"decoder_norm": {"scale": _arr(EMB)}}
  for layer in range(NUM_LAYERS):
    slot = layer % CYCLE
    block = {
        "input_layernorm": {"scale": _arr(EMB)},
        "moe_block": {
            "gate": {"kernel": _arr(EMB, EXPERTS)},
            "wo": _arr(EXPERTS, wo_intermediate, EMB),
        },
    }
    if fused:
      block["moe_block"]["wi"] = _arr(EXPERTS, EMB, moe_intermediate * 2)
    else:
      block["moe_block"]["wi_0"] = _arr(EXPERTS, EMB, MOE_DIM)
      block["moe_block"]["wi_1"] = _arr(EXPERTS, EMB, MOE_DIM)
    if slot == CYCLE - 1:
      block["self_attention"] = {"query": {"kernel": _arr(EMB, 2, 4)}}
    else:
      block["linear_attention"] = {"conv": {"kernel": _arr(EMB, 1, 4)}}
    decoder[f"layers_{layer}"] = block
  return {
      "token_embedder": {"embedding": _arr(16, EMB)},
      "decoder": decoder,
  }


class ScannedToUnrolledMappingTest(unittest.TestCase):
  """The scanned/unrolled index map is the whole job; pin it down exactly."""

  def test_every_layer_maps_to_its_cycle_slot_and_block(self):
    converter = MaxTextToMaxTextConverter(_config())
    out = converter.convert(_source_tree(True), _target_tree())
    src = _source_tree(True)["base"]["decoder"]["layers"]

    for layer in range(NUM_LAYERS):
      slot, block = layer % CYCLE, layer // CYCLE
      got = out["decoder"][f"layers_{layer}"]["input_layernorm"]["scale"]
      want = jnp.take(src[f"layer_{slot}"]["input_layernorm"]["scale"], block, axis=SCAN_AXIS)
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  def test_distinct_layers_within_a_cycle_are_not_confused(self):
    """layers_0 and layers_1 share a scan block but are different slots."""
    converter = MaxTextToMaxTextConverter(_config())
    out = converter.convert(_source_tree(True), _target_tree())["decoder"]
    self.assertFalse(
        np.array_equal(
            np.asarray(out["layers_0"]["input_layernorm"]["scale"]),
            np.asarray(out["layers_1"]["input_layernorm"]["scale"]),
        )
    )

  def test_hybrid_layer_types_both_transfer(self):
    """GDN slots and the full-attention slot have different subtrees."""
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), _target_tree())["decoder"]
    self.assertIn("conv", out["layers_0"]["linear_attention"])
    self.assertIn("query", out["layers_3"]["self_attention"])

  def test_non_layer_params_pass_through(self):
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), _target_tree())
    np.testing.assert_array_equal(
        np.asarray(out["token_embedder"]["embedding"]),
        np.asarray(_arr(16, EMB)),
    )

  def test_nested_scan_layout_converts_identically(self):
    """The nested-scan layout converts to the same rollout weights as the per-slot layout."""
    target = _target_tree()
    legacy = traverse_util.flatten_dict(MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), target))
    nested = traverse_util.flatten_dict(MaxTextToMaxTextConverter(_config()).convert(_nested_source_tree(True), target))
    self.assertEqual(set(legacy), set(nested))
    for key, want in legacy.items():
      np.testing.assert_array_equal(
          np.asarray(nested[key]),
          np.asarray(want),
          err_msg=f"{'.'.join(map(str, key))} differs between the per-slot and nested layouts",
      )

  def test_nested_local_layers_not_matching_the_cycle_are_rejected(self):
    """A `local_layers` axis must hold exactly the cycle's local slots, or slots would be dropped silently."""
    for num_slots in (CYCLE - 2, CYCLE):
      with self.subTest(num_slots=num_slots):
        source = _nested_source_tree(True)
        local = source["base"]["decoder"]["layers"]["local_layers"]
        local["input_layernorm"]["scale"] = jnp.take(
            local["input_layernorm"]["scale"], jnp.arange(num_slots) % (CYCLE - 1), axis=SCAN_AXIS + 1
        )
        with self.assertRaisesRegex(ConversionPlanError, "nested cycle-slot axis"):
          MaxTextToMaxTextConverter(_config()).convert(source, _target_tree())

  def test_nested_local_layers_cast_only_the_selected_slot(self):
    """Every slot's group reads the whole `local_layers` source, so the slot must be taken before the cast."""
    source = _nested_source_tree(True)
    local = traverse_util.flatten_dict(source["base"]["decoder"]["layers"]["local_layers"])
    slot_shapes = {
        ".".join(("decoder", "layers", "local_layers") + key): value.shape[: SCAN_AXIS + 1] + value.shape[SCAN_AXIS + 2 :]
        for key, value in local.items()
    }
    cast_shapes = []
    real_cast = weight_converter._apply_dtype_cast  # pylint: disable=protected-access

    def recording_cast(val, tgt_dtype, src_key):
      if "local_layers" in src_key:
        cast_shapes.append((src_key, val.shape))
      return real_cast(val, tgt_dtype, src_key)

    with mock.patch.object(weight_converter, "_apply_dtype_cast", side_effect=recording_cast):
      MaxTextToMaxTextConverter(_config()).convert(source, _target_tree())
    self.assertTrue(cast_shapes)
    for src_key, shape in cast_shapes:
      self.assertEqual(shape, slot_shapes[src_key], src_key)

  def test_plan_is_built_once_and_reused(self):
    converter = MaxTextToMaxTextConverter(_config())
    converter.convert(_source_tree(True), _target_tree())
    plan = converter._plan  # pylint: disable=protected-access
    converter.convert(_source_tree(True), _target_tree())
    self.assertIs(plan, converter._plan)  # pylint: disable=protected-access


class MoEFusionTest(unittest.TestCase):

  def test_split_source_fuses_into_target_wi(self):
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), _target_tree())
    wi = out["decoder"]["layers_0"]["moe_block"]["wi"]
    self.assertEqual(wi.shape, (EXPERTS, EMB, MOE_DIM * 2))

  def test_padded_target_intermediate_is_honoured(self):
    """The rollout pads the MoE intermediate dim for GMM_v2; shapes must match."""
    padded = 16
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), _target_tree(moe_intermediate=padded))
    self.assertEqual(
        out["decoder"]["layers_0"]["moe_block"]["wi"].shape,
        (EXPERTS, EMB, padded * 2),
    )

  def test_concat_layout_places_gate_before_up(self):
    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT)
    out = converter.convert(_source_tree(True), _target_tree())
    wi = np.asarray(out["decoder"]["layers_0"]["moe_block"]["wi"])
    src = _source_tree(True)["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    wi_0 = np.asarray(jnp.take(src["wi_0"], 0, axis=SCAN_AXIS))
    np.testing.assert_array_equal(wi[..., :MOE_DIM], wi_0)

  def test_padded_wo_is_zero_padded_not_repeated(self):
    """`wo`'s intermediate dim is its *contracting* axis.

    When the rollout pads it (qwen3.5 does; qwen3-30b happens not to), the pad
    must be zeros so the padded lanes contribute nothing to the output.
    Repeating the rows instead would double-count every padded lane, and for a
    pad that is not an integer multiple it cannot even be expressed -- which is
    how this was found: `_MOE_MLP_WEIGHTS` omitted `wo`, sending it down the
    repeat branch, where 16 % 6 != 0 raises ShapeMismatchError.
    """
    padded = 16
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), _target_tree(wo_intermediate=padded))
    wo = np.asarray(out["decoder"]["layers_0"]["moe_block"]["wo"])
    self.assertEqual(wo.shape, (EXPERTS, padded, EMB))

    src = _source_tree(True)["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    expected = np.asarray(jnp.take(src["wo"], 0, axis=SCAN_AXIS))
    np.testing.assert_array_equal(wo[:, :MOE_DIM, :], expected)
    np.testing.assert_array_equal(wo[:, MOE_DIM:, :], np.zeros((EXPERTS, padded - MOE_DIM, EMB)))

  def test_unfused_target_takes_wi_0_and_wi_1_directly(self):
    out = MaxTextToMaxTextConverter(_config()).convert(_source_tree(False), _target_tree(fused=False))
    moe = out["decoder"]["layers_0"]["moe_block"]
    self.assertIn("wi_0", moe)
    self.assertIn("wi_1", moe)
    self.assertNotIn("wi", moe)

  def test_shared_expert_mlp_fusion_in_target_and_target_free_modes(self):
    """Tests fusing MlpBlock (`shared_expert`) `wi_0`/`wi_1` into 3D `wi` (`(emb, 2, mlp)`)."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    for slot in range(CYCLE):
      base = (slot + 1) * 2000
      source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]["shared_expert"] = {
          "wi_0": {
              "kernel": _scanned(EMB, MOE_DIM, offset=base),
              "kernel_scale": _scanned(1, MOE_DIM, offset=base + 10),
          },
          "wi_1": {
              "kernel": _scanned(EMB, MOE_DIM, offset=base + 20),
              "kernel_scale": _scanned(1, MOE_DIM, offset=base + 30),
          },
          "wo": {
              "kernel": _scanned(MOE_DIM, EMB, offset=base + 40),
              "kernel_scale": _scanned(1, EMB, offset=base + 50),
          },
      }
    for layer in range(NUM_LAYERS):
      target["decoder"][f"layers_{layer}"]["moe_block"]["shared_expert"] = {
          "wi": {
              "kernel": _arr(EMB, 2, MOE_DIM),
              "kernel_scale": _arr(1, 2, MOE_DIM),
          },
          "wo": {
              "kernel": _arr(MOE_DIM, EMB),
              "kernel_scale": _arr(1, EMB),
          },
      }

    out = MaxTextToMaxTextConverter(_config()).convert(source, target)
    se0 = out["decoder"]["layers_0"]["moe_block"]["shared_expert"]
    self.assertEqual(se0["wi"]["kernel"].shape, (EMB, 2, MOE_DIM))
    self.assertEqual(se0["wi"]["kernel_scale"].shape, (1, 2, MOE_DIM))
    src_se0 = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["shared_expert"]
    w0_expected = np.asarray(jnp.take(src_se0["wi_0"]["kernel"], 0, axis=SCAN_AXIS))
    w1_expected = np.asarray(jnp.take(src_se0["wi_1"]["kernel"], 0, axis=SCAN_AXIS))
    np.testing.assert_array_equal(np.asarray(se0["wi"]["kernel"])[:, 0, :], w0_expected)
    np.testing.assert_array_equal(np.asarray(se0["wi"]["kernel"])[:, 1, :], w1_expected)

    # Target-free mode fuses only when the rollout opts in with rollout_fused_mlp (prefuse_moe_weights alone does not).
    cfg_tf = _config(rollout_fused_mlp=True, prefuse_moe_weights=True)
    out_tf = MaxTextToMaxTextConverter(cfg_tf, prefuse_moe_weights=True).convert(source, target_state=None)
    out_tf_root = out_tf["base"] if "base" in out_tf else out_tf
    se0_tf = out_tf_root["decoder"]["layers_0"]["moe_block"]["shared_expert"]
    self.assertEqual(se0_tf["wi"]["kernel"].shape, (EMB, 2, MOE_DIM))
    self.assertEqual(se0_tf["wi"]["kernel_scale"].shape, (1, 2, MOE_DIM))
    out_prefuse = MaxTextToMaxTextConverter(_config(prefuse_moe_weights=True), prefuse_moe_weights=True).convert(
        source, target_state=None
    )
    se0_prefuse = (out_prefuse["base"] if "base" in out_prefuse else out_prefuse)["decoder"]["layers_0"]["moe_block"]
    self.assertEqual(set(se0_prefuse["shared_expert"]), {"wi_0", "wi_1", "wo"})

  def _shared_expert_per_tensor_trees(self, target_wi_scale_shape):
    """Source / target trees whose shared_expert wi_0 and wi_1 have distinct per-tensor scales (0.1 and 5.0)."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    for slot in range(CYCLE):
      base = (slot + 1) * 2000
      source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]["shared_expert"] = {
          "wi_0": {"kernel": _scanned(EMB, MOE_DIM, offset=base), "kernel_scale": jnp.full((NUM_BLOCKS,), 0.1)},
          "wi_1": {"kernel": _scanned(EMB, MOE_DIM, offset=base + 20), "kernel_scale": jnp.full((NUM_BLOCKS,), 5.0)},
          "wo": {"kernel": _scanned(MOE_DIM, EMB, offset=base + 40), "kernel_scale": _scanned(1, EMB, offset=base + 50)},
      }
    for layer in range(NUM_LAYERS):
      target["decoder"][f"layers_{layer}"]["moe_block"]["shared_expert"] = {
          "wi": {"kernel": _arr(EMB, 2, MOE_DIM), "kernel_scale": jnp.zeros(target_wi_scale_shape)},
          "wo": {"kernel": _arr(MOE_DIM, EMB), "kernel_scale": _arr(1, EMB)},
      }
    return source, target

  def test_mlp_fusion_keeps_per_branch_per_tensor_scales(self):
    """Per-tensor wi_0 / wi_1 scales fuse to (1, 2, 1), like `fuse_wi_weights`; one shared () scale is rejected."""
    want = np.array([[[0.1], [5.0]]], np.float32)
    source, target = self._shared_expert_per_tensor_trees((1, 2, 1))
    out = MaxTextToMaxTextConverter(_config()).convert(source, target)
    wi = out["decoder"]["layers_5"]["moe_block"]["shared_expert"]["wi"]
    np.testing.assert_allclose(np.asarray(wi["kernel_scale"]), want)

    out_tf = MaxTextToMaxTextConverter(_config(rollout_fused_mlp=True)).convert(source, target_state=None)
    out_tf = out_tf["base"] if "base" in out_tf else out_tf
    wi_tf = out_tf["decoder"]["layers_5"]["moe_block"]["shared_expert"]["wi"]
    np.testing.assert_allclose(np.asarray(wi_tf["kernel_scale"]), want)

    source, target = self._shared_expert_per_tensor_trees(())
    with self.assertRaisesRegex(ConversionPlanError, "needs one scale per branch"):
      MaxTextToMaxTextConverter(_config()).convert(source, target)

  def test_unscanned_mlp_fusion(self):
    """An unscanned MlpBlock (e.g. `mtp_block`) fuses in place; a 1D scale becomes (1, 2, N), a bias (2, N)."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    source["base"]["mtp_block"] = {
        "mlp": {
            "wi_0": {"kernel": _arr(EMB, MOE_DIM), "kernel_scale": _arr(MOE_DIM), "bias": _arr(MOE_DIM)},
            "wi_1": {
                "kernel": _arr(EMB, MOE_DIM, offset=100),
                "kernel_scale": _arr(MOE_DIM, offset=100),
                "bias": _arr(MOE_DIM, offset=100),
            },
        }
    }
    target["mtp_block"] = {
        "mlp": {"wi": {"kernel": _arr(EMB, 2, MOE_DIM), "kernel_scale": _arr(1, 2, MOE_DIM), "bias": _arr(2, MOE_DIM)}}
    }
    wi = MaxTextToMaxTextConverter(_config()).convert(source, target)["mtp_block"]["mlp"]["wi"]
    np.testing.assert_array_equal(np.asarray(wi["kernel"])[:, 1, :], np.asarray(_arr(EMB, MOE_DIM, offset=100)))
    np.testing.assert_array_equal(np.asarray(wi["kernel_scale"])[0, 1], np.asarray(_arr(MOE_DIM, offset=100)))
    np.testing.assert_array_equal(np.asarray(wi["bias"])[1], np.asarray(_arr(MOE_DIM, offset=100)))

    # Target-free (keys without a scanned `layers` token): same fused layout when the rollout opts in.
    out_tf = MaxTextToMaxTextConverter(_config(rollout_fused_mlp=True)).convert(source, target_state=None)
    mlp_tf = (out_tf["base"] if "base" in out_tf else out_tf)["mtp_block"]["mlp"]
    self.assertEqual(set(mlp_tf), {"wi"})
    for name in ("kernel", "kernel_scale", "bias"):
      np.testing.assert_array_equal(np.asarray(mlp_tf["wi"][name], np.float32), np.asarray(wi[name], np.float32))


class NestedCycleSlotTest(unittest.TestCase):
  """`_take_cycle_slot` finds the nested `local_layers` slot axis, also for rank-2 per-tensor scale leaves."""

  def test_slot_axis_for_kernels_and_per_tensor_scales(self):
    # pylint: disable=protected-access
    converter = MaxTextToMaxTextConverter(_config())  # param_scan_axis=1
    group = pytypes.SimpleNamespace(local_index=1, source_path="decoder.layers.local_layers.mlp.wi_0.kernel_scale")
    # A per-tensor () scale nests to (cycle - 1, num_blocks): slots on axis 0.
    scale = _arr(CYCLE - 1, NUM_BLOCKS)
    np.testing.assert_array_equal(np.asarray(converter._take_cycle_slot(scale, group)), np.asarray(scale[1]))
    abstract = converter._take_cycle_slot(jax.ShapeDtypeStruct((CYCLE - 1, NUM_BLOCKS), jnp.float32), group)
    self.assertEqual(abstract.shape, (NUM_BLOCKS,))
    # A kernel keeps its slots on scan_axis + 1.
    kernel = _arr(EMB, NUM_BLOCKS, CYCLE - 1, MOE_DIM)
    np.testing.assert_array_equal(np.asarray(converter._take_cycle_slot(kernel, group)), np.asarray(kernel[:, :, 1]))


class TargetFreeMlpFusionScopeTest(unittest.TestCase):
  """Target-free fusion only covers MlpBlocks, which the rollout adapter fuses."""

  def test_kimi_dense_mlp_stays_split(self):
    source = _source_tree(True)
    mlp = {"wi_0": {"kernel": _arr(EMB, MOE_DIM)}, "wi_1": {"kernel": _arr(EMB, MOE_DIM)}}
    source["base"]["mtp_block"] = {"mlp": mlp}
    for decoder_block, want in (("default", {"wi"}), ("kimi_linear", {"wi_0", "wi_1"})):
      with self.subTest(decoder_block=decoder_block):
        cfg = _config(rollout_fused_mlp=True, decoder_block=decoder_block)
        self.assertEqual(MaxTextToMaxTextConverter(cfg).fuse_mlp, decoder_block == "default")
        out = MaxTextToMaxTextConverter(cfg).convert(source, target_state=None)
        self.assertEqual(set((out["base"] if "base" in out else out)["mtp_block"]["mlp"]), want)


class CoverageValidationTest(unittest.TestCase):
  """vLLM boots on dummy weights, so an unmatched target must not be silent."""

  def test_unmatched_target_param_raises(self):
    target = _target_tree()
    target["decoder"]["layers_0"]["mystery_block"] = {"kernel": _arr(EMB, EMB)}
    with self.assertRaises(ConversionPlanError) as ctx:
      MaxTextToMaxTextConverter(_config()).convert(_source_tree(True), target)
    self.assertIn("mystery_block", str(ctx.exception))

  def test_untransferred_source_param_raises(self):
    source = _source_tree(True)
    source["base"]["decoder"]["layers"]["layer_0"]["stray"] = {"kernel": _scanned(EMB)}
    with self.assertRaises(ConversionPlanError) as ctx:
      MaxTextToMaxTextConverter(_config()).convert(source, _target_tree())
    self.assertIn("stray", str(ctx.exception))

  def test_allowlisted_source_param_is_tolerated(self):
    source = _source_tree(True)
    source["base"]["vision_tower"] = {"proj": {"kernel": _arr(EMB, EMB)}}
    converter = MaxTextToMaxTextConverter(_config(), allow_unused_source_keys=("vision_tower",))
    converter.convert(source, _target_tree())  # must not raise

  def test_layer_count_not_divisible_by_cycle_raises(self):
    with self.assertRaises(ConversionPlanError):
      MaxTextToMaxTextConverter(_config(num_decoder_layers=NUM_LAYERS + 1))

  def test_wrong_scan_axis_is_reported(self):
    converter = MaxTextToMaxTextConverter(_config(param_scan_axis=0))
    with self.assertRaises(ConversionPlanError) as ctx:
      converter.convert(_source_tree(True), _target_tree())
    self.assertIn("scanned blocks", str(ctx.exception))


class WeightConverterModeDispatchTest(unittest.TestCase):
  """`WeightConverter` fronts both modes; the selector is `rules`."""

  def test_rules_none_runs_direct_maxtext_to_maxtext(self):
    converter = WeightConverter(rules=None, config=_config())
    out = converter.convert(_source_tree(True), target_state=_target_tree())
    self.assertIn("layers_0", out["decoder"])
    self.assertEqual(
        out["decoder"]["layers_0"]["moe_block"]["wi"].shape,
        (EXPERTS, EMB, MOE_DIM * 2),
    )

  def test_rules_none_requires_config(self):
    with self.assertRaises(ValueError):
      WeightConverter(rules=None)

  def test_empty_rule_list_is_rejected(self):
    """`rules=[]` would convert nothing and leave vLLM on dummy weights."""
    with self.assertRaises(ValueError) as ctx:
      WeightConverter(rules=[], config=_config())
    self.assertIn("dummy", str(ctx.exception))

  def test_rules_given_runs_torchax_renaming(self):
    converter = WeightConverter(
        rules=[Rule(["base.token_embedder.embedding"], "model.embed_tokens.weight")],
        tp=1,
    )
    out = converter.convert(_source_tree(True))
    np.testing.assert_array_equal(
        np.asarray(out["model"]["embed_tokens"]["weight"]),
        np.asarray(_arr(16, EMB)),
    )

  def test_rules_that_match_nothing_raise(self):
    converter = WeightConverter(rules=[Rule(["no.such.key"], "model.x")], tp=1)
    with self.assertRaises(ValueError) as ctx:
      converter.convert(_source_tree(True))
    self.assertIn("dummy weights", str(ctx.exception))

  def test_direct_only_models_have_no_hf_rule_table(self):
    """qwen3.5 is direct-path-only; its registry entry must be None, not []."""
    self.assertIsNone(MODEL_TO_CONVERSION_RULES["qwen35_moe"])
    self.assertTrue(MODEL_TO_CONVERSION_RULES["qwen3_moe"])


def _mesh(devices):
  return jax.sharding.Mesh(np.asarray(devices).reshape(2, 2), ("fsdp", "tensor"))


def _device_id_set(x):
  """Device ids backing an array, via its mesh."""
  return {int(d.id) for d in np.asarray(x.sharding.mesh.devices).flatten()}


def _place(tree, mesh, spec_for):
  """Commits every leaf of `tree` to `mesh` with the spec `spec_for` returns."""
  flat = traverse_util.flatten_dict(tree)
  return traverse_util.unflatten_dict(
      {key: jax.device_put(value, jax.sharding.NamedSharding(mesh, spec_for(key, value))) for key, value in flat.items()}
  )


@unittest.skipIf(
    jax.device_count() < 8,
    "needs 8 devices; set XLA_FLAGS=--xla_force_host_platform_device_count=8",
)
class CrossMeshPlacementTest(unittest.TestCase):
  """The converter must not let rollout-mesh devices into its computations.

  On a split Pathways cluster the trainer and rollout own disjoint halves of the
  device list, and the only legal mesh crossing is the resharding step that runs
  *after* conversion. If any converter op inherits its device assignment from
  the target instead of the source, the resulting executable spans both meshes
  and a worker dies with "ExecuteShard attempted to execute on device id N which
  is not addressable by this client" -- which on Pathways takes the whole
  JobSet down rather than raising a catchable Python error.

  These tests reproduce that topology on CPU: source on devices 0-3, target on
  devices 4-7.
  """

  def setUp(self):
    super().setUp()
    devices = jax.devices()
    self.src_mesh = _mesh(devices[:4])
    self.tgt_mesh = _mesh(devices[4:8])
    self.src_ids = {int(d.id) for d in devices[:4]}
    self.tgt_ids = {int(d.id) for d in devices[4:8]}

  @staticmethod
  def _target_spec(key, value):
    # Shard the fused MoE kernel so `_get_n_shards` reports >1 off the *target*
    # mesh -- the exact metadata read that must not drag the target mesh into
    # the computation. Everything else is replicated, which still commits the
    # array to its mesh.
    if key[-1] == "wi" and value.shape[-1] % 2 == 0:
      return jax.sharding.PartitionSpec(None, None, "tensor")
    return jax.sharding.PartitionSpec()

  def _converted(self, moe_intermediate=MOE_DIM, target_mesh=None):
    source = _place(_source_tree(True), self.src_mesh, lambda *_: jax.sharding.PartitionSpec())
    target = _place(
        _target_tree(moe_intermediate=moe_intermediate),
        target_mesh if target_mesh is not None else self.tgt_mesh,
        self._target_spec,
    )
    converter = MaxTextToMaxTextConverter(_config())
    return converter.convert(source, target), target

  def test_no_converted_weight_lands_on_the_target_mesh(self):
    out, _ = self._converted()
    leaked = {
        ".".join(map(str, key)): sorted(_device_id_set(value) & self.tgt_ids)
        for key, value in traverse_util.flatten_dict(out).items()
        if _device_id_set(value) & self.tgt_ids
    }
    self.assertEqual(leaked, {}, f"converted weights placed on rollout-mesh devices: {leaked}")

  def test_every_converted_weight_stays_on_the_source_mesh(self):
    out, _ = self._converted()
    for key, value in traverse_util.flatten_dict(out).items():
      self.assertTrue(
          _device_id_set(value) <= self.src_ids,
          f"{'.'.join(map(str, key))} spans devices "
          f"{sorted(_device_id_set(value))}, expected a subset of "
          f"{sorted(self.src_ids)}",
      )

  def test_splitting_the_meshes_does_not_change_the_values(self):
    """Only the target's *placement* differs; the layout math is held constant.

    Both runs shard the fused `wi` two ways, so `_get_n_shards` is 2 in each and
    the interleave layout is identical. Any difference is therefore placement
    leaking into the result rather than a legitimate layout change.
    """
    cross_mesh, _ = self._converted()
    same_mesh, _ = self._converted(target_mesh=self.src_mesh)
    cross_flat = traverse_util.flatten_dict(cross_mesh)
    for key, want in traverse_util.flatten_dict(same_mesh).items():
      np.testing.assert_array_equal(
          np.asarray(cross_flat[key]),
          np.asarray(want),
          err_msg=f"{'.'.join(map(str, key))} differs across meshes",
      )

  def test_padded_moe_fusion_stays_on_the_source_mesh(self):
    """The padding path reads pad amounts off the target sharding."""
    out, _ = self._converted(moe_intermediate=MOE_DIM + 2)
    for key, value in traverse_util.flatten_dict(out).items():
      self.assertTrue(
          _device_id_set(value) <= self.src_ids,
          f"{'.'.join(map(str, key))} leaked to {sorted(_device_id_set(value))}",
      )


def _profile_conversion_worker(is_streaming, result_queue):
  """Worker process to profile memory usage during conversion."""
  num_layers = 16
  cycle = 2
  scaled_emb = 128
  scaled_experts = 8
  scaled_mlp = 256
  blocks = num_layers // cycle

  cfg = pytypes.SimpleNamespace(
      kv_tp_size=1,
      moe_mlp_tp_size=1,
      dtype="bfloat16",
      fp8_moe=False,
      rollout_fp8_moe=False,
      rollout_fp8_full=False,
      inhomogeneous_layer_cycle_interval=cycle,
      num_decoder_layers=num_layers,
      param_scan_axis=1,
      padded_base_moe_mlp_dim=scaled_mlp,
      prefuse_moe_weights=True,
      weight_dtype=jnp.float32,
  )

  def _arr(*shape):  # pylint: disable=redefined-outer-name
    return jnp.ones(shape, dtype=jnp.float32)

  layers = {}
  for slot in range(cycle):
    layers[f"layer_{slot}"] = {
        "input_layernorm": {"scale": _arr(scaled_emb, blocks)},
        "post_self_attention_layernorm": {"scale": _arr(scaled_emb, blocks)},
        "self_attention": {
            "query": {"kernel": _arr(scaled_emb, blocks, 4, 32)},
            "key": {"kernel": _arr(scaled_emb, blocks, 2, 32)},
            "value": {"kernel": _arr(scaled_emb, blocks, 2, 32)},
            "out": {"kernel": _arr(4, blocks, 32, scaled_emb)},
        },
        "moe_block": {
            "gate": {"kernel": _arr(scaled_emb, blocks, scaled_experts)},
            "wi_0": _arr(scaled_experts, blocks, scaled_emb, scaled_mlp),
            "wi_1": _arr(scaled_experts, blocks, scaled_emb, scaled_mlp),
            "wo": _arr(scaled_experts, blocks, scaled_mlp, scaled_emb),
        },
    }
  scaled_source = {
      "base": {
          "token_embedder": {"embedding": _arr(256, scaled_emb)},
          "decoder": {"decoder_norm": {"scale": _arr(scaled_emb)}, "layers": layers},
      }
  }

  converter = MaxTextToMaxTextConverter(cfg, prefuse_moe_weights=True)
  gc.collect()
  before_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

  if is_streaming:
    for piece in converter.convert_streaming(scaled_source, target_state=None, groups_per_piece=1):
      del piece
      gc.collect()
  else:
    out = converter.convert(scaled_source, target_state=None)
    del out
    gc.collect()

  after_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  result_queue.put(after_rss - before_rss)


class TargetFreeConversionTest(unittest.TestCase):
  """Comprehensive test suite for target-free key synthesis and execution."""

  def test_case_0_raiden_unscan_fails_on_hybrid_cycle(self):
    from maxtext.integration.tunix.weight_mapping import raiden_unscan  # pylint: disable=import-outside-toplevel

    source = _source_tree(True)
    with self.assertRaises(ValueError) as ctx:
      raiden_unscan.unscan_layers(source, num_layers=NUM_LAYERS, scan_axis=SCAN_AXIS)
    self.assertIn("expected axis 1 to be 8 (num_layers=8, cycle_interval=1)", str(ctx.exception))

  def test_case_1_homogeneous_target_free_unroll(self):
    cfg = _config(inhomogeneous_layer_cycle_interval=1, num_decoder_layers=4)
    source = {
        "base": {
            "token_embedder": {"embedding": _arr(16, EMB)},
            "decoder": {
                "decoder_norm": {"scale": _arr(EMB)},
                "layers": {
                    "input_layernorm": {"scale": _arr(EMB, 4)},
                    "self_attention": {"query": {"kernel": _arr(EMB, 4, 2, 4)}},
                },
            },
        }
    }
    converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    self.assertIn("token_embedder", out_root)
    self.assertIn("decoder", out_root)
    for i in range(4):
      layer_key = f"layers_{i}"
      self.assertIn(layer_key, out_root["decoder"])
      scale = getattr(
          out_root["decoder"][layer_key]["input_layernorm"]["scale"],
          "value",
          out_root["decoder"][layer_key]["input_layernorm"]["scale"],
      )
      query = getattr(
          out_root["decoder"][layer_key]["self_attention"]["query"]["kernel"],
          "value",
          out_root["decoder"][layer_key]["self_attention"]["query"]["kernel"],
      )
      self.assertEqual(scale.shape, (EMB,))
      self.assertEqual(query.shape, (EMB, 2, 4))

  def test_case_2_hybrid_cycle_target_free_unroll(self):
    cfg = _config()
    source = _source_tree(True)
    converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    src_layers = source["base"]["decoder"]["layers"]
    for layer in range(NUM_LAYERS):
      slot, block = layer % CYCLE, layer // CYCLE
      got = getattr(
          out_root["decoder"][f"layers_{layer}"]["input_layernorm"]["scale"],
          "value",
          out_root["decoder"][f"layers_{layer}"]["input_layernorm"]["scale"],
      )
      want = jnp.take(src_layers[f"layer_{slot}"]["input_layernorm"]["scale"], block, axis=SCAN_AXIS)
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  def test_case_3_prefused_moe_target_free(self):
    from maxtext.integration.vllm.convert_utils import compute_padded_moe_mlp_dim  # pylint: disable=import-outside-toplevel

    # Verify helper across topologies
    self.assertEqual(compute_padded_moe_mlp_dim(512, 2, 128), 512)
    self.assertEqual(compute_padded_moe_mlp_dim(512, 4, 128), 1024)
    self.assertEqual(compute_padded_moe_mlp_dim(512, 8, 128), 2048)

    # Verify target-free prefused MoE with padded dim
    padded_dim = 16
    cfg = _config(padded_base_moe_mlp_dim=padded_dim, prefuse_moe_weights=True)
    source = _source_tree(True)
    converter = MaxTextToMaxTextConverter(cfg, prefuse_moe_weights=True)
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    wi = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wi"], "value", out_root["decoder"]["layers_0"]["moe_block"]["wi"]
    )
    wo = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wo"], "value", out_root["decoder"]["layers_0"]["moe_block"]["wo"]
    )
    self.assertEqual(wi.shape, (EXPERTS, EMB, padded_dim * 2))
    self.assertEqual(wo.shape, (EXPERTS, padded_dim, EMB))

  def test_case_4_abstract_evaluation(self):
    cfg = _config(padded_base_moe_mlp_dim=16, prefuse_moe_weights=True)

    def to_struct(x):
      arr = getattr(x, "value", x)
      return jax.ShapeDtypeStruct(arr.shape, arr.dtype)

    abstract_source = jax.tree_util.tree_map(to_struct, _source_tree(True))
    converter = MaxTextToMaxTextConverter(cfg, prefuse_moe_weights=True)
    out = converter.convert(abstract_source, target_state=None)
    out_root = out["base"] if "base" in out else out
    for leaf in jax.tree_util.tree_leaves(out):
      val = getattr(leaf, "value", leaf)
      self.assertIsInstance(val, jax.ShapeDtypeStruct)
    wi = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wi"], "value", out_root["decoder"]["layers_0"]["moe_block"]["wi"]
    )
    self.assertEqual(wi.shape, (EXPERTS, EMB, 32))

  def test_case_5_parity_vs_raiden_unscan_on_homogeneous(self):
    from maxtext.integration.tunix.weight_mapping import raiden_unscan  # pylint: disable=import-outside-toplevel

    cfg = pytypes.SimpleNamespace(
        kv_tp_size=1,
        moe_mlp_tp_size=1,
        dtype="bfloat16",
        fp8_moe=False,
        rollout_fp8_moe=False,
        rollout_fp8_full=False,
        num_decoder_layers=4,
        inhomogeneous_layer_cycle_interval=1,
        param_scan_axis=1,
        weight_dtype=jnp.bfloat16,
        prefuse_moe_weights=False,
    )
    raw_source = {
        "token_embedder": {"embedding": _arr(16, EMB)},
        "decoder": {
            "decoder_norm": {"scale": _arr(EMB)},
            "layers": {
                "input_layernorm": {"scale": _arr(EMB, 4)},
                "self_attention": {"query": {"kernel": _arr(EMB, 4, 2, 4)}},
            },
        },
    }
    bf16_source = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        raw_source,
    )
    baseline_out = raiden_unscan.unscan_layers(bf16_source, num_layers=4, scan_axis=1)

    converter = MaxTextToMaxTextConverter(cfg, prefuse_moe_weights=False, target_dtype=jnp.bfloat16)
    converter_out = converter.convert(raw_source, target_state=None)

    base_flat = traverse_util.flatten_dict(baseline_out)
    conv_flat = traverse_util.flatten_dict(converter_out)

    self.assertEqual(set(base_flat.keys()), set(conv_flat.keys()))
    for k, base_val in base_flat.items():
      v_base = getattr(base_val, "value", base_val)
      v_conv = getattr(conv_flat[k], "value", conv_flat[k])
      self.assertEqual(v_base.shape, v_conv.shape, f"Shape mismatch at {k}")
      self.assertEqual(v_base.dtype, v_conv.dtype, f"Dtype mismatch at {k}")
      np.testing.assert_array_equal(np.asarray(v_base), np.asarray(v_conv), err_msg=f"Value mismatch at {k}")

  def test_case_6_streaming_piece_count_and_parity(self):
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    pieces = list(converter.convert_streaming(source, target_state=None, groups_per_piece=1))
    self.assertEqual(len(pieces), len(converter._direct._groups))  # pylint: disable=protected-access

    # Parity check against fresh non-streaming converter
    fresh_converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    expected_out = fresh_converter.convert(source, target_state=None)

    merged_flat = {}
    for piece in pieces:
      piece_flat = traverse_util.flatten_dict(piece)
      for k, v in piece_flat.items():
        self.assertNotIn(k, merged_flat, f"Duplicate key across pieces: {k}")
        merged_flat[k] = v

    expected_flat = traverse_util.flatten_dict(expected_out)
    self.assertEqual(set(merged_flat.keys()), set(expected_flat.keys()))
    for k, exp_val in expected_flat.items():
      v_exp = getattr(exp_val, "value", exp_val)
      v_got = getattr(merged_flat[k], "value", merged_flat[k])
      self.assertEqual(v_exp.shape, v_got.shape, f"Shape mismatch at {k}")
      self.assertEqual(v_exp.dtype, v_got.dtype, f"Dtype mismatch at {k}")
      np.testing.assert_array_equal(np.asarray(v_exp), np.asarray(v_got), err_msg=f"Value mismatch at {k}")

  def test_case_7_streaming_piece_batching(self):
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    pieces = list(converter.convert_streaming(source, target_state=None, groups_per_piece=2))
    num_groups = len(converter._direct._groups)  # pylint: disable=protected-access
    expected_piece_count = (num_groups + 1) // 2
    self.assertEqual(len(pieces), expected_piece_count)

    fresh_converter = WeightConverter(config=cfg, rollout_backend="maxtext")
    expected_out = fresh_converter.convert(source, target_state=None)
    expected_flat = traverse_util.flatten_dict(expected_out)

    merged_flat = {}
    for piece in pieces:
      piece_flat = traverse_util.flatten_dict(piece)
      for k, v in piece_flat.items():
        self.assertNotIn(k, merged_flat, f"Duplicate key across pieces: {k}")
        merged_flat[k] = v

    self.assertEqual(set(merged_flat.keys()), set(expected_flat.keys()))
    for k, exp_val in expected_flat.items():
      v_exp = getattr(exp_val, "value", exp_val)
      v_got = getattr(merged_flat[k], "value", merged_flat[k])
      np.testing.assert_array_equal(np.asarray(v_exp), np.asarray(v_got))

  def test_case_8_weight_converter_convert_streaming_dispatch(self):
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    # Direct MaxText mode delegates correctly
    direct_wc = WeightConverter(config=cfg, rollout_backend="maxtext")
    pieces = list(direct_wc.convert_streaming(source, target_state=None))
    self.assertGreater(len(pieces), 0)

    # Torchax rules mode raises NotImplementedError
    rule = Rule(source_patterns=["some_pattern"], target_pattern="some_target")
    torchax_wc = WeightConverter(rules=[rule], rollout_backend="torchax")
    with self.assertRaises(NotImplementedError):
      list(torchax_wc.convert_streaming(source))

  def test_case_9_target_free_kv_head_replication(self):
    cfg = _config(
        base_num_kv_heads=2,
        inhomogeneous_layer_cycle_interval=1,
        num_decoder_layers=2,
    )
    key_val = _scanned(EMB, 2, 4)
    value_val = _scanned(EMB, 2, 4)
    source = {
        "base": {
            "decoder": {
                "layers": {
                    "self_attention": {
                        "key": {"kernel": key_val},
                        "value": {"kernel": value_val},
                    }
                }
            }
        }
    }

    # 1. Successful replication: kv_tp_size=4, base_num_kv_heads=2 -> kv_replication=2
    converter = WeightConverter(
        config=cfg,
        kv_tp_size=4,
        rollout_backend="maxtext",
    )
    self.assertEqual(converter._direct.kv_replication, 2)  # pylint: disable=protected-access
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    for layer_idx in range(2):
      layer_key = f"layers_{layer_idx}"
      key_kernel = getattr(
          out_root["decoder"][layer_key]["self_attention"]["key"]["kernel"],
          "value",
          out_root["decoder"][layer_key]["self_attention"]["key"]["kernel"],
      )
      self.assertEqual(key_kernel.shape, (EMB, 4, 4))
      # Heads 0 and 1 are repeated along axis -2
      np.testing.assert_array_equal(key_kernel[:, 0, :], key_kernel[:, 1, :])
      np.testing.assert_array_equal(key_kernel[:, 2, :], key_kernel[:, 3, :])

    # 2. Divisibility failure: kv_tp_size=3, base_num_kv_heads=2
    with self.assertRaises(ValueError) as ctx:
      WeightConverter(
          config=cfg,
          kv_tp_size=3,
          rollout_backend="maxtext",
      )
    self.assertIn("must be divisible by base_num_kv_heads", str(ctx.exception))

  def test_case_10_target_free_dtype_cast_f32_to_bf16_all_param_kinds(self):
    cfg = _config(
        base_num_kv_heads=2,
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
        weight_dtype=jnp.float32,
        rollout_weight_dtype=jnp.bfloat16,
    )
    source = _source_tree(True)
    # Add an unscanned router/gate param, a KV kernel for replication, and a non-floating leaf.
    source["base"]["decoder"]["layers"]["layer_3"]["self_attention"]["key"] = {"kernel": _scanned(EMB, 2, 4, offset=4600)}
    source["base"]["decoder"]["router_gate"] = {
        "kernel": _arr(EMB, EXPERTS, offset=9000),
        "step_count": jnp.asarray([1, 2], dtype=jnp.int32),
    }

    converter = WeightConverter(
        config=cfg,
        kv_tp_size=4,
        rollout_backend="maxtext",
    )
    out = converter.convert(source, target_state=None)
    flat_out = traverse_util.flatten_dict(out)

    # Check MoE gate kernel, dense query kernel, norm scales, fused wi, wo, and KV-replicated key kernel.
    expected_bf16_paths = [
        ("base", "token_embedder", "embedding"),
        ("base", "decoder", "decoder_norm", "scale"),
        ("base", "decoder", "router_gate", "kernel"),
        ("base", "decoder", "layers_0", "input_layernorm", "scale"),
        ("base", "decoder", "layers_0", "moe_block", "gate", "kernel"),
        ("base", "decoder", "layers_0", "moe_block", "wi"),
        ("base", "decoder", "layers_0", "moe_block", "wo"),
        ("base", "decoder", "layers_3", "self_attention", "query", "kernel"),
        ("base", "decoder", "layers_3", "self_attention", "key", "kernel"),
    ]
    for path in expected_bf16_paths:
      self.assertIn(path, flat_out, f"Missing expected converted path: {path}")
      leaf = getattr(flat_out[path], "value", flat_out[path])
      self.assertEqual(leaf.dtype, jnp.bfloat16, f"Expected bfloat16 at {path}, got {leaf.dtype}")

    # Every floating leaf across the entire output must be bfloat16; integer leaves stay int32.
    for path, param in flat_out.items():
      leaf = getattr(param, "value", param)
      if path[-1] == "step_count":
        self.assertEqual(leaf.dtype, jnp.int32)
      else:
        self.assertEqual(leaf.dtype, jnp.bfloat16, f"Expected bfloat16 at {path}, got {leaf.dtype}")

  def test_case_11_target_free_rejects_fp8_target_dtype(self):
    source = _source_tree(True)
    for bad_dtype in ("float8_e4m3fn", jnp.float8_e4m3fn, "float8_e5m2", jnp.float8_e5m2):
      with self.subTest(bad_dtype=bad_dtype):
        cfg = _config(
            inhomogeneous_layer_cycle_interval=CYCLE,
            num_decoder_layers=NUM_LAYERS,
            prefuse_moe_weights=True,
            weight_dtype=jnp.float32,
            rollout_weight_dtype=bad_dtype,
        )
        converter = WeightConverter(config=cfg, rollout_backend="maxtext")
        with self.assertRaisesRegex(ConversionPlanError, "Unsupported target_dtype"):
          converter.convert(source, target_state=None)

  def test_case_12_target_free_dtype_matches_rollout_per_module_rule(self):
    """Each module is emitted in the dtype the rollout model allocates it in.

    Raiden's preflight rejects any leaf whose item size differs from the rollout
    buffer. The rollout allocates parameters via `get_weight_dtype(config, module)`
    (decoder_norm and the attention q/k norms read `config.weight_dtype`
    directly), which today returns `config.weight_dtype` for every non-FP8
    config, so one cast to `rollout_weight_dtype` covers every module. The rollout
    config sets `float32_gate_logits=True` and the tree includes the modules that
    branches keyed on that flag store in float32 (MoE gate, norms, GDN
    parameters, shared_expert_gate, logits_dense): if `get_weight_dtype` gains
    such a per-module rule, this test fails until the converter mirrors it.
    """
    rollout_cfg = pytypes.SimpleNamespace(
        kv_tp_size=1,
        moe_mlp_tp_size=1,
        fp8_moe=False,
        rollout_fp8_moe=False,
        rollout_fp8_full=False,
        weight_dtype=jnp.dtype(jnp.bfloat16),
        dtype=jnp.dtype(jnp.bfloat16),
        float32_gate_logits=True,
    )
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
        weight_dtype=jnp.float32,
        rollout_weight_dtype=rollout_cfg.weight_dtype,
    )
    source = _source_tree(True)
    decoder = source["base"]["decoder"]
    gdn_layer = decoder["layers"]["layer_0"]
    gdn_layer["post_attention_layernorm"] = {"scale": _scanned(EMB, offset=5000)}
    gdn_layer["moe_block"]["gate"]["bias"] = _scanned(EXPERTS, offset=5100)
    gdn_layer["moe_block"]["shared_expert_gate"] = {"kernel": _scanned(EMB, 1, offset=5200)}
    gdn_layer["linear_attention"].update(
        {
            "in_proj_ba": {"kernel": _scanned(EMB, 4, offset=5300)},
            "conv1d": {"kernel": _scanned(4, 1, 8, offset=5400)},
            "A_log": _scanned(2, offset=5500),
            "dt_bias": _scanned(2, offset=5600),
            "norm": {"scale": _scanned(4, offset=5700)},
        }
    )
    attn_slot = CYCLE - 1
    attention = decoder["layers"][f"layer_{attn_slot}"]["self_attention"]
    attention["query_norm"] = {"scale": _scanned(4, offset=5800)}
    attention["key_norm"] = {"scale": _scanned(4, offset=5900)}
    decoder["logits_dense"] = {"kernel": _arr(EMB, 16, offset=6000)}

    out = WeightConverter(config=cfg, rollout_backend="maxtext").convert(source, target_state=None)
    flat_out = traverse_util.flatten_dict(out)

    # Output path -> module name the rollout passes to `get_weight_dtype`; None means
    # the rollout reads `config.weight_dtype` directly.
    expected = {
        ("base", "token_embedder", "embedding"): "token_embedder",
        ("base", "decoder", "decoder_norm", "scale"): None,
        ("base", "decoder", "logits_dense", "kernel"): "logits_dense",
    }
    per_slot = {
        0: {
            ("input_layernorm", "scale"): "norm",
            ("post_attention_layernorm", "scale"): "norm",
            ("moe_block", "gate", "kernel"): "gate",
            ("moe_block", "gate", "bias"): "gate",
            ("moe_block", "shared_expert_gate", "kernel"): "shared_expert_gate",
            ("linear_attention", "in_proj_ba", "kernel"): "in_proj_ba",
            ("linear_attention", "conv1d", "kernel"): "conv1d",
            ("linear_attention", "A_log"): "A_log",
            ("linear_attention", "dt_bias"): "dt_bias",
            ("linear_attention", "norm", "scale"): "norm",
        },
        attn_slot: {
            ("self_attention", "query_norm", "scale"): None,
            ("self_attention", "key_norm", "scale"): None,
        },
    }
    for block in range(NUM_BLOCKS):
      for slot, modules in per_slot.items():
        layer_key = ("base", "decoder", f"layers_{block * CYCLE + slot}")
        expected.update({layer_key + suffix: module for suffix, module in modules.items()})

    for path, module in expected.items():
      with self.subTest(path=".".join(path)):
        self.assertIn(path, flat_out)
        want = rollout_cfg.weight_dtype if module is None else get_weight_dtype(rollout_cfg, module)
        leaf = getattr(flat_out[path], "value", flat_out[path])
        self.assertEqual(leaf.dtype, jnp.dtype(want))

  def test_case_13_dcp_moe_fusion_uses_single_shard(self):
    """Under DCP (tp=4, kv_tp_size=4, moe_mlp_tp_size=1), MoE wi must fuse with n_shards=1."""
    cfg = _config(prefuse_moe_weights=True)
    source = _source_tree(True)
    src_moe = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    expected_wi_0 = np.asarray(jnp.take(src_moe["wi_0"], 0, axis=SCAN_AXIS))
    expected_wi_1 = np.asarray(jnp.take(src_moe["wi_1"], 0, axis=SCAN_AXIS))
    expected_concat = np.concatenate([expected_wi_0, expected_wi_1], axis=-1)

    # 1. Target-free DCP conversion (kv_tp_size=4, moe_mlp_tp_size=1 resolved from config when omitted)
    converter = WeightConverter(
        config=_config(prefuse_moe_weights=True, kv_tp_size=4, moe_mlp_tp_size=1),
        tp=4,
        prefuse_moe_weights=True,
        rollout_backend="maxtext",
    )
    self.assertEqual(converter.kv_tp_size, 4)
    self.assertEqual(converter.moe_mlp_tp_size, 1)
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    wi_tf = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
        "value",
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
    )
    np.testing.assert_array_equal(np.asarray(wi_tf), expected_concat)

    # 2. Target-guided DCP conversion where target wi is expert-sharded over dcp on axis 0
    if jax.device_count() >= 4:
      dcp_mesh = jax.sharding.Mesh(
          np.asarray(jax.devices()[:4]).reshape(1, 2, 2),
          ("attn_dp", "model", "dcp"),
      )
      target = _place(
          _target_tree(),
          dcp_mesh,
          lambda key, val: (
              jax.sharding.PartitionSpec("dcp", None, None) if key[-1] == "wi" else jax.sharding.PartitionSpec()
          ),
      )
      guided_converter = WeightConverter(rules=None, config=cfg, tp=4)
      guided_out = guided_converter.convert(source, target_state=target)
      wi_guided = guided_out["decoder"]["layers_0"]["moe_block"]["wi"]
      np.testing.assert_array_equal(np.asarray(wi_guided), expected_concat)

  def test_case_14_nested_scan_layout_target_free(self):
    """Target-free conversion reads the nested `Qwen3NextScannableBlock` layout to the per-slot answer.

    One `local_layers` source feeds a plan group per cycle slot, so it must stay
    available until the last of those groups has run.
    """
    cfg = _config(padded_base_moe_mlp_dim=MOE_DIM + 2, prefuse_moe_weights=True)

    def convert(source, streaming):
      converter = MaxTextToMaxTextConverter(cfg, prefuse_moe_weights=True)
      if streaming:
        flat = {}
        for piece in converter.convert_streaming(source, target_state=None, groups_per_piece=1):
          flat.update(traverse_util.flatten_dict(piece))
        return flat
      return traverse_util.flatten_dict(converter.convert(source, target_state=None))

    for streaming in (False, True):
      with self.subTest(streaming=streaming):
        legacy = convert(_source_tree(True), streaming)
        nested = convert(_nested_source_tree(True), streaming)
        self.assertEqual(set(legacy), set(nested))
        for key, want in legacy.items():
          np.testing.assert_array_equal(
              np.asarray(getattr(nested[key], "value", nested[key])),
              np.asarray(getattr(want, "value", want)),
              err_msg=f"{'.'.join(map(str, key))} differs between the per-slot and nested layouts",
          )

    def to_struct(x):
      return jax.ShapeDtypeStruct(x.shape, x.dtype)

    abstract = {
        key: getattr(value, "value", value).shape
        for key, value in convert(jax.tree_util.tree_map(to_struct, _nested_source_tree(True)), False).items()
    }
    self.assertEqual(abstract, {key: getattr(value, "value", value).shape for key, value in legacy.items()})

  def test_case_10_moe_fp8_weight_sync(self):
    """Verifies BF16 trainer -> MoE FP8 sampler weight sync with per-channel scales."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    target = _target_tree(fused=True)
    # Convert target MoE layers to float8 and add scale tensors
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out = converter.convert(source, target_state=target)

    for layer in range(NUM_LAYERS):
      moe_out = out["decoder"][f"layers_{layer}"]["moe_block"]
      wi = getattr(moe_out["wi"], "value", moe_out["wi"])
      wi_scale = getattr(moe_out["wi_scale"], "value", moe_out["wi_scale"])
      wo = getattr(moe_out["wo"], "value", moe_out["wo"])
      wo_scale = getattr(moe_out["wo_scale"], "value", moe_out["wo_scale"])

      self.assertEqual(wi.dtype, jnp.float8_e4m3fn)
      self.assertEqual(wi.shape, (EXPERTS, EMB, MOE_DIM * 2))
      self.assertEqual(wi_scale.dtype, jnp.float32)
      self.assertEqual(wi_scale.shape, (EXPERTS, 1, MOE_DIM * 2))

      self.assertEqual(wo.dtype, jnp.float8_e4m3fn)
      self.assertEqual(wo.shape, (EXPERTS, MOE_DIM, EMB))
      self.assertEqual(wo_scale.dtype, jnp.float32)
      self.assertEqual(wo_scale.shape, (EXPERTS, 1, EMB))

      # Scales should be positive non-zero floats
      self.assertTrue(bool(jnp.all(wi_scale > 0)))
      self.assertTrue(bool(jnp.all(wo_scale > 0)))

  def test_case_11_moe_fp8_weight_sync_unfused(self):
    """prefuse_moe_weights=false: the rollout keeps wi_0/wi_1, and each gets its own per-channel scale."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=False,
    )
    source = _source_tree(True)
    target = _target_tree(fused=False)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      for name, out_dim in (("wi_0", MOE_DIM), ("wi_1", MOE_DIM), ("wo", EMB)):
        moe[name] = moe[name].astype(jnp.float8_e4m3fn)
        moe[f"{name}_scale"] = jnp.ones((EXPERTS, 1, out_dim), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out = converter.convert(source, target_state=target)

    for layer in range(NUM_LAYERS):
      slot, block = layer % CYCLE, layer // CYCLE
      src_moe = source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]
      moe_out = out["decoder"][f"layers_{layer}"]["moe_block"]
      for name, out_dim in (("wi_0", MOE_DIM), ("wi_1", MOE_DIM), ("wo", EMB)):
        q = getattr(moe_out[name], "value", moe_out[name])
        scale = getattr(moe_out[f"{name}_scale"], "value", moe_out[f"{name}_scale"])
        self.assertEqual(q.dtype, jnp.float8_e4m3fn, name)
        self.assertEqual(scale.shape, (EXPERTS, 1, out_dim), name)
        want = jnp.take(src_moe[name], block, axis=SCAN_AXIS).astype(jnp.float32)
        got = q.astype(jnp.float32) * scale
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0.07, atol=0, err_msg=name)

  def test_case_12_fp8_scale_target_without_fp8_moe_raises(self):
    """A rollout with FP8 scales but a converter that does not quantize fails at plan time."""
    cfg = _config(inhomogeneous_layer_cycle_interval=CYCLE, num_decoder_layers=NUM_LAYERS, prefuse_moe_weights=True)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "FP8 scale"):
      converter.convert(_source_tree(True), target_state=target)

  def test_case_13_moe_fp8_scale_target_listed_first(self):
    """An FP8 group whose first target is the (E, 1, out) scale still aligns the weight to the weight target."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    want = converter.convert(_source_tree(True), target_state=target)

    # Targets are sorted by slice index only, so reversing the plan puts each scale ahead of its weight.
    direct = converter._direct  # pylint: disable=protected-access
    direct._plan = list(reversed(direct._plan))  # pylint: disable=protected-access
    src_flat = traverse_util.flatten_dict(weight_converter._to_pure_dict(_source_tree(True)))  # pylint: disable=protected-access
    src_flat = {k[1:]: v for k, v in src_flat.items() if k and k[0] == "base"}
    direct._groups = _group_plan(direct._plan, fp8_moe=True, src_flat=src_flat)  # pylint: disable=protected-access
    fp8_groups = [g for g in direct._groups if g.quantize_to_fp8]  # pylint: disable=protected-access
    self.assertTrue(fp8_groups)
    self.assertTrue(all(str(g.targets[0][1][-1]).endswith("_scale") for g in fp8_groups))
    got = converter.convert(_source_tree(True), target_state=target)

    for layer in range(NUM_LAYERS):
      for name in ("wi", "wi_scale", "wo", "wo_scale"):
        g = got["decoder"][f"layers_{layer}"]["moe_block"][name]
        w = want["decoder"][f"layers_{layer}"]["moe_block"][name]
        g, w = getattr(g, "value", g), getattr(w, "value", w)
        np.testing.assert_array_equal(np.asarray(g, np.float32), np.asarray(w, np.float32), err_msg=name)

  def test_case_14_moe_fp8_quantizes_each_block_once(self):
    """A block feeds both a weight and a scale target; it is quantized once, not once per target."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    with mock.patch.object(
        weight_converter, "quantize_weight_per_channel", wraps=weight_converter.quantize_weight_per_channel
    ) as quantize:
      converter.convert(_source_tree(True), target_state=target)

    fp8_groups = [g for g in converter._direct._groups if g.quantize_to_fp8]  # pylint: disable=protected-access
    num_targets = sum(len(g.targets) for g in fp8_groups)
    num_blocks = sum(len({idx for idx, _ in g.targets}) for g in fp8_groups)
    self.assertEqual(num_targets, 2 * num_blocks)  # a weight and a scale per block
    self.assertEqual(quantize.call_count, num_blocks)

  def test_case_15_gpt_oss_path_fuses_and_gets_fp8_scales(self):
    """GptOssMlp has no 'moe' or 'expert' in its name, but rank 4 (unrolled rank 3) identifies it as MoE."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    for slot in range(CYCLE):
      block = source["base"]["decoder"]["layers"][f"layer_{slot}"]
      block["GptOssMlp"] = block.pop("moe_block")

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out

    for layer in range(NUM_LAYERS):
      gpt_mlp = out_root["decoder"][f"layers_{layer}"]["GptOssMlp"]
      self.assertIn("wi", gpt_mlp)
      self.assertIn("wi_scale", gpt_mlp)
      self.assertIn("wo", gpt_mlp)
      self.assertIn("wo_scale", gpt_mlp)
      self.assertEqual(getattr(gpt_mlp["wi"], "value", gpt_mlp["wi"]).dtype, jnp.float8_e4m3fn)
      self.assertEqual(getattr(gpt_mlp["wi_scale"], "value", gpt_mlp["wi_scale"]).dtype, jnp.float32)

  def test_case_16_dense_mlp_and_shared_experts_get_no_fp8_scales(self):
    """Dense mlp and shared_experts have unrolled rank 2, so fp8_moe=True does not quantize or add scales."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    for slot in range(CYCLE):
      block = source["base"]["decoder"]["layers"][f"layer_{slot}"]
      block["mlp"] = {
          "wi_0": _scanned(EMB, MOE_DIM, offset=1000),
          "wi_1": _scanned(EMB, MOE_DIM, offset=2000),
          "wo": _scanned(MOE_DIM, EMB, offset=3000),
      }
      block["shared_experts"] = {
          "wi_0": _scanned(EMB, MOE_DIM, offset=4000),
          "wi_1": _scanned(EMB, MOE_DIM, offset=5000),
          "wo": _scanned(MOE_DIM, EMB, offset=6000),
      }

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out

    for layer in range(NUM_LAYERS):
      for mod in ("mlp", "shared_experts"):
        sub = out_root["decoder"][f"layers_{layer}"][mod]
        self.assertNotIn("wi_scale", sub)
        self.assertNotIn("wo_scale", sub)
        self.assertNotIn("wi_0_scale", sub)
        self.assertNotIn("wi_1_scale", sub)
        for key in sub:
          self.assertNotEqual(getattr(sub[key], "value", sub[key]).dtype, jnp.float8_e4m3fn)
          self.assertEqual(getattr(sub[key], "value", sub[key]).dtype, jnp.float32)

  def test_case_17_nested_scan_target_free_fp8(self):
    """Verifies target-free FP8 MoE conversion on the production nested scan layout."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    nested_source = _nested_source_tree(True)
    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out = converter.convert(nested_source, target_state=None)
    out_root = out["base"] if "base" in out else out

    converter_unquantized = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
    ref_out = converter_unquantized.convert(nested_source, target_state=None)
    ref_root = ref_out["base"] if "base" in ref_out else ref_out

    for layer in range(NUM_LAYERS):
      moe = out_root["decoder"][f"layers_{layer}"]["moe_block"]
      ref_moe = ref_root["decoder"][f"layers_{layer}"]["moe_block"]
      self.assertIn("wi", moe)
      self.assertIn("wi_scale", moe)
      self.assertIn("wo", moe)
      self.assertIn("wo_scale", moe)

      wi = getattr(moe["wi"], "value", moe["wi"])
      wi_scale = getattr(moe["wi_scale"], "value", moe["wi_scale"])
      wo = getattr(moe["wo"], "value", moe["wo"])
      wo_scale = getattr(moe["wo_scale"], "value", moe["wo_scale"])

      self.assertEqual(wi.dtype, jnp.float8_e4m3fn)
      self.assertEqual(wi.shape, (EXPERTS, EMB, MOE_DIM * 2))
      self.assertEqual(wi_scale.dtype, jnp.float32)
      self.assertEqual(wi_scale.shape, (EXPERTS, 1, MOE_DIM * 2))

      self.assertEqual(wo.dtype, jnp.float8_e4m3fn)
      self.assertEqual(wo.shape, (EXPERTS, MOE_DIM, EMB))
      self.assertEqual(wo_scale.dtype, jnp.float32)
      self.assertEqual(wo_scale.shape, (EXPERTS, 1, EMB))

      self.assertTrue(bool(jnp.all(wi_scale > 0)))
      self.assertTrue(bool(jnp.all(wo_scale > 0)))

      ref_wi = getattr(ref_moe["wi"], "value", ref_moe["wi"])
      ref_wo = getattr(ref_moe["wo"], "value", ref_moe["wo"])
      wi_dequant = jnp.asarray(wi, dtype=jnp.float32) * wi_scale
      wo_dequant = jnp.asarray(wo, dtype=jnp.float32) * wo_scale
      np.testing.assert_allclose(np.asarray(wi_dequant), np.asarray(ref_wi), rtol=0.07, atol=0.05)
      np.testing.assert_allclose(np.asarray(wo_dequant), np.asarray(ref_wo), rtol=0.07, atol=0.05)

  def test_case_18_target_dtype_none_preserves_exact_dtypes(self):
    """When target_dtype=None (as set by Tunix RL orchestrator), leaves preserve exact trainer dtypes."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source = _source_tree(True)
    # Give gate float32 dtype and attention bfloat16 dtype
    source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["gate"]["kernel"] = jnp.ones(
        source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["gate"]["kernel"].shape,
        dtype=jnp.float32,
    )
    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", target_dtype=None)
    converter._direct.target_dtype = None  # pylint: disable=protected-access
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out

    gate_kernel = out_root["decoder"]["layers_0"]["moe_block"]["gate"]["kernel"]
    self.assertEqual(getattr(gate_kernel, "value", gate_kernel).dtype, jnp.float32)

  def test_case_19_moe_tp_size_1_uses_single_shard_even_when_kv_tp_1(self):
    """For an unsharded source, moe_mlp_tp_size=1 must produce n_shards=1 even when kv_tp_size=1 and tp=1."""
    cfg = _config(prefuse_moe_weights=True, kv_tp_size=1, moe_mlp_tp_size=1)
    source = _source_tree(True)
    src_moe = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    expected_wi_0 = np.asarray(jnp.take(src_moe["wi_0"], 0, axis=SCAN_AXIS))
    expected_wi_1 = np.asarray(jnp.take(src_moe["wi_1"], 0, axis=SCAN_AXIS))
    expected_concat = np.concatenate([expected_wi_0, expected_wi_1], axis=-1)

    converter = weight_converter.WeightConverter(config=cfg, tp=1, rollout_backend="maxtext")
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    wi_tf = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
        "value",
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
    )
    np.testing.assert_allclose(np.asarray(wi_tf), expected_concat)

  def test_case_20_default_tp_rollout_uses_tp_shards(self):
    """Under default TP rollout (tp=2, kv_tp_size=1, moe_mlp_tp_size=1), n_shards falls back to tp=2."""
    cfg = _config(prefuse_moe_weights=True, kv_tp_size=1, moe_mlp_tp_size=1)
    source = _source_tree(True)
    converter = weight_converter.WeightConverter(config=cfg, tp=2, rollout_backend="maxtext")
    out = converter.convert(source, target_state=None)
    out_root = out["base"] if "base" in out else out
    wi_tf = getattr(
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
        "value",
        out_root["decoder"]["layers_0"]["moe_block"]["wi"],
    )
    src_moe = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    expected_wi_0 = np.asarray(jnp.take(src_moe["wi_0"], 0, axis=SCAN_AXIS))
    expected_wi_1 = np.asarray(jnp.take(src_moe["wi_1"], 0, axis=SCAN_AXIS))
    plain_concat = np.concatenate([expected_wi_0, expected_wi_1], axis=-1)
    self.assertFalse(np.allclose(np.asarray(wi_tf), plain_concat))

  def test_case_21_fp8_moe_without_scale_target_raises(self):
    """Target-based conversion with fp8_moe=True into a rollout tree without scales raises ConversionPlanError."""
    cfg = _config(inhomogeneous_layer_cycle_interval=CYCLE, num_decoder_layers=NUM_LAYERS, prefuse_moe_weights=True)
    source = _source_tree(True)
    target = _target_tree(fused=True)  # target has no _scale leaves
    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "has no corresponding FP8 scale"):
      converter.convert(source, target_state=target)

  def test_case_22_target_free_fp8_quantizes_from_bf16(self):
    """In target-free mode with float32 trainer weights and target_dtype=None, FP8 quantizes from bfloat16."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
    )
    source_f32 = _source_tree(True)
    moe = source_f32["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    moe["wi_0"] = moe["wi_0"].astype(jnp.float32)
    moe["wi_1"] = moe["wi_1"].astype(jnp.float32)
    moe["wo"] = moe["wo"].astype(jnp.float32)

    source_bf16 = _source_tree(True)
    moe_bf16 = source_bf16["base"]["decoder"]["layers"]["layer_0"]["moe_block"]
    moe_bf16["wi_0"] = moe["wi_0"].astype(jnp.bfloat16)
    moe_bf16["wi_1"] = moe["wi_1"].astype(jnp.bfloat16)
    moe_bf16["wo"] = moe["wo"].astype(jnp.bfloat16)

    converter_f32 = weight_converter.WeightConverter(
        config=cfg, rollout_backend="maxtext", fp8_moe=True, target_dtype=None
    )
    converter_f32._direct.target_dtype = None  # pylint: disable=protected-access
    out_f32 = converter_f32.convert(source_f32, target_state=None)

    converter_bf16 = weight_converter.WeightConverter(
        config=cfg, rollout_backend="maxtext", fp8_moe=True, target_dtype=None
    )
    converter_bf16._direct.target_dtype = None  # pylint: disable=protected-access
    out_bf16 = converter_bf16.convert(source_bf16, target_state=None)

    out_root_f32 = out_f32["base"] if "base" in out_f32 else out_f32
    out_root_bf16 = out_bf16["base"] if "base" in out_bf16 else out_bf16
    wi_f32 = getattr(
        out_root_f32["decoder"]["layers_0"]["moe_block"]["wi"],
        "value",
        out_root_f32["decoder"]["layers_0"]["moe_block"]["wi"],
    )
    wi_bf16 = getattr(
        out_root_bf16["decoder"]["layers_0"]["moe_block"]["wi"],
        "value",
        out_root_bf16["decoder"]["layers_0"]["moe_block"]["wi"],
    )
    wi_scale_f32 = getattr(
        out_root_f32["decoder"]["layers_0"]["moe_block"]["wi_scale"],
        "value",
        out_root_f32["decoder"]["layers_0"]["moe_block"]["wi_scale"],
    )
    wi_scale_bf16 = getattr(
        out_root_bf16["decoder"]["layers_0"]["moe_block"]["wi_scale"],
        "value",
        out_root_bf16["decoder"]["layers_0"]["moe_block"]["wi_scale"],
    )
    np.testing.assert_array_equal(np.asarray(wi_f32), np.asarray(wi_bf16))
    np.testing.assert_array_equal(np.asarray(wi_scale_f32), np.asarray(wi_scale_bf16))

  def test_case_23_fp8_moe_without_src_flat_raises(self):
    """Grouping an FP8 plan without src_flat fails loudly rather than misreporting fp8_moe."""
    cfg = _config(inhomogeneous_layer_cycle_interval=CYCLE, num_decoder_layers=NUM_LAYERS, prefuse_moe_weights=True)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    converter.convert(_source_tree(True), target_state=target)
    direct = converter._direct  # pylint: disable=protected-access
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "without src_flat"):
      _group_plan(direct._plan, fp8_moe=True)  # pylint: disable=protected-access

  def test_case_24_fp8_scale_on_non_expert_target_raises(self):
    """Rollout target having a scale leaf on a non-expert tensor raises ConversionPlanError."""
    cfg = _config(inhomogeneous_layer_cycle_interval=CYCLE, num_decoder_layers=NUM_LAYERS, prefuse_moe_weights=True)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
      # Non-expert 2D gate kernel unexpectedly having a scale in target
      moe["gate"]["kernel_scale"] = jnp.ones((1, EXPERTS), dtype=jnp.float32)

    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "not an FP8-quantized MoE expert weight"):
      converter.convert(_source_tree(True), target_state=target)

  def test_case_25_target_free_reuses_compiled_groups_and_nested_sharding(self):
    """Target-free conversion caches per-group JITs and keeps 5D sharding."""
    cfg = _config(
        inhomogeneous_layer_cycle_interval=CYCLE,
        num_decoder_layers=NUM_LAYERS,
        prefuse_moe_weights=True,
        kv_tp_size=1,
        moe_mlp_tp_size=1,
    )
    source_1 = _nested_source_tree(True)
    source_2 = jax.tree.map(lambda x: x * 2.0, source_1)

    converter = weight_converter.WeightConverter(config=cfg, tp=1, rollout_backend="maxtext", fp8_moe=True)
    with mock.patch.object(
        weight_converter,
        "quantize_weight_per_channel",
        wraps=weight_converter.quantize_weight_per_channel,
    ) as spy_quant:
      out_1 = converter.convert(source_1, target_state=None)
      first_trace_calls = spy_quant.call_count
      self.assertGreater(first_trace_calls, 0)
      out_2 = converter.convert(source_2, target_state=None)
      self.assertEqual(spy_quant.call_count, first_trace_calls)

    direct = converter._direct  # pylint: disable=protected-access
    compiled_indices = {idx for idx, _, _ in direct._compiled_target_free_groups}  # pylint: disable=protected-access
    identity_indices = {
        idx for idx, grp in enumerate(direct._groups) if grp.op == "identity"  # pylint: disable=protected-access
    }
    self.assertGreater(len(identity_indices), 0)
    self.assertTrue(compiled_indices.isdisjoint(identity_indices))

    root_1 = out_1["base"] if "base" in out_1 else out_1
    root_2 = out_2["base"] if "base" in out_2 else out_2
    raw_s1 = root_1["decoder"]["layers_0"]["moe_block"]["wi_scale"]
    raw_s2 = root_2["decoder"]["layers_0"]["moe_block"]["wi_scale"]
    scale_1 = raw_s1.get_value() if isinstance(raw_s1, nnx.Variable) else raw_s1
    scale_2 = raw_s2.get_value() if isinstance(raw_s2, nnx.Variable) else raw_s2
    np.testing.assert_allclose(np.asarray(scale_2), np.asarray(scale_1) * 2.0, rtol=1e-5)

    # Verify rank-5 nested-scan local_layers sharded on moe_dim (axis 4)
    # resolves n_shards=2 before entering jax.jit when tp=1.
    devs = jax.devices()
    if len(devs) >= 2:
      mesh = jax.sharding.Mesh(np.asarray(devs[:2]), ("tp",))
      sharded_src = _nested_source_tree(True)
      local_layers = sharded_src["base"]["decoder"]["layers"]["local_layers"]
      local_moe = local_layers["moe_block"]
      spec_5d = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, None, None, "tp"))
      local_moe["wi_0"] = jax.device_put(local_moe["wi_0"], spec_5d)
      local_moe["wi_1"] = jax.device_put(local_moe["wi_1"], spec_5d)

      conv_sharded = weight_converter.WeightConverter(config=cfg, tp=1, rollout_backend="maxtext", fp8_moe=False)
      out_sharded = conv_sharded.convert(sharded_src, target_state=None)
      root_sharded = out_sharded["base"] if "base" in out_sharded else out_sharded
      raw_wi = root_sharded["decoder"]["layers_0"]["moe_block"]["wi"]
      wi_sharded = raw_wi.get_value() if isinstance(raw_wi, nnx.Variable) else raw_wi
      wi_0_l0 = np.asarray(local_moe["wi_0"])[:, 0, 0]
      wi_1_l0 = np.asarray(local_moe["wi_1"])[:, 0, 0]
      plain_concat = np.concatenate([wi_0_l0, wi_1_l0], axis=-1)
      self.assertFalse(np.allclose(np.asarray(wi_sharded, dtype=np.float32), plain_concat))

  def test_case_26_rollout_mesh_alignment_default_off_cached_and_multidevice(self):
    """Default-off is a no-op; enabled aligns identity, scanned, nested, and FP8 scales on 4 devices."""
    if jax.device_count() < 4:
      self.skipTest("needs 4 devices; set XLA_FLAGS=--xla_force_host_platform_device_count=8")
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = jax.sharding.Mesh(devices, ("fsdp", "expert"))
    pspec = jax.sharding.PartitionSpec

    def _put(arr, spec):
      return jax.device_put(arr, jax.sharding.NamedSharding(mesh, spec))

    cfg = _config(
        num_decoder_layers=2,
        inhomogeneous_layer_cycle_interval=1,
        param_scan_axis=1,
        prefuse_moe_weights=False,
        fp8_moe=True,
        rollout_weight_dtype="bfloat16",
    )
    src_tree = {
        "base": {
            # Large identity 2D: (64, 32) bf16 = 4096 B >= 2048 B. (1, 4) -> rollout (2, 1) => (4, 1).
            "token_embedder": {
                "embedding": _put(
                    jnp.arange(64 * 32, dtype=jnp.float32).reshape(64, 32),
                    pspec(None, ("fsdp", "expert")),
                ),
            },
            "decoder": {
                "layers": {
                    # Large scanned 2D: (64, 2, 32) -> (64, 32) bf16 = 4096 B. (4, 1) -> rollout (1, 2) => (2, 2).
                    "gdn": {
                        "in_proj_qkvz": {
                            "kernel": _put(
                                jnp.arange(64 * 2 * 32, dtype=jnp.float32).reshape(64, 2, 32),
                                pspec(("fsdp", "expert"), None, None),
                            ),
                        },
                    },
                    # Small scanned 2D: (16, 2, 8) -> (16, 8) bf16 = 256 B. (4, 1) -> rollout (1, 1) => (1, 1).
                    "gate": {
                        "kernel": _put(
                            jnp.arange(16 * 2 * 8, dtype=jnp.float32).reshape(16, 2, 8),
                            pspec(("fsdp", "expert"), None, None),
                        ),
                    },
                    # Large scanned 3D: (16, 2, 8, 16) -> (16, 8, 16) bf16 = 4096 B. (4, 1, 1) -> (1, 2, 1) => (2, 2, 1).
                    "full_attn": {
                        "query": {
                            "kernel": _put(
                                jnp.arange(16 * 2 * 8 * 16, dtype=jnp.float32).reshape(16, 2, 8, 16),
                                pspec(("fsdp", "expert"), None, None, None),
                            ),
                        },
                    },
                    # FP8 MoE wo stays (2, 1, 2); wo_scale aligns from (2, 1, 2) -> (2, 1, 1).
                    "moe": {
                        "routed_experts": {
                            "wo": _put(
                                jnp.arange(8 * 2 * 8 * 16, dtype=jnp.float32).reshape(8, 2, 8, 16),
                                pspec("expert", None, None, "fsdp"),
                            ),
                        },
                    },
                },
            },
        },
    }

    def _mesh_shape(leaf):
      arr = getattr(leaf, "value", leaf)
      local = arr.sharding.shard_shape(arr.shape)
      return tuple(int(g // s) for g, s in zip(arr.shape, local))

    # 1. Default-off converter preserves original trainer shardings and 3-tuple cache keys.
    conv_off = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True)
    out_off = conv_off.convert(src_tree, target_state=None)
    off_base = out_off["base"]
    self.assertEqual(_mesh_shape(off_base["token_embedder"]["embedding"]), (1, 4))
    self.assertEqual(_mesh_shape(off_base["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (4, 1))
    self.assertEqual(_mesh_shape(off_base["decoder"]["layers_0"]["gate"]["kernel"]), (4, 1))
    self.assertEqual(_mesh_shape(off_base["decoder"]["layers_0"]["full_attn"]["query"]["kernel"]), (4, 1, 1))
    self.assertEqual(_mesh_shape(off_base["decoder"]["layers_0"]["moe"]["routed_experts"]["wo"]), (2, 1, 2))
    self.assertEqual(_mesh_shape(off_base["decoder"]["layers_0"]["moe"]["routed_experts"]["wo_scale"]), (2, 1, 2))
    self.assertEqual(conv_off._direct._compiled_aligned_target_free_groups, {})  # pylint: disable=protected-access

    # 2. Enabled alignment reshards bit-identically inside cached per-group JITs.
    rollout_mesh_shapes = {"model.token_embedder.embedding": [2, 1]}
    for layer_idx in range(2):
      rollout_mesh_shapes.update(
          {
              f"decoder.layers.{layer_idx}.gdn.in_proj_qkvz.kernel": [1, 2],
              f"decoder.layers.{layer_idx}.gate.kernel": [1, 1],
              f"decoder.layers.{layer_idx}.full_attn.query.kernel": [1, 2, 1],
              f"decoder.layers.{layer_idx}.moe.routed_experts.wo": [2, 1, 1],
              f"decoder.layers.{layer_idx}.moe.routed_experts.wo_scale": [2, 1, 1],
          }
      )

    for debug in (False, True):
      with self.subTest(debug=debug):
        conv_on = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=True, debug=debug)
        conv_on.set_rollout_mesh_shapes(rollout_mesh_shapes, replicate_max_bytes=2048)
        out_on = conv_on.convert(src_tree, target_state=None)
        on_base = out_on["base"]
        self.assertEqual(_mesh_shape(on_base["token_embedder"]["embedding"]), (4, 1))
        for layer_idx in range(2):
          layer = on_base["decoder"][f"layers_{layer_idx}"]
          self.assertEqual(_mesh_shape(layer["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))
          self.assertEqual(_mesh_shape(layer["gate"]["kernel"]), (1, 1))
          self.assertEqual(_mesh_shape(layer["full_attn"]["query"]["kernel"]), (2, 2, 1))
          self.assertEqual(_mesh_shape(layer["moe"]["routed_experts"]["wo"]), (2, 1, 2))
          self.assertEqual(_mesh_shape(layer["moe"]["routed_experts"]["wo_scale"]), (2, 1, 1))

        flat_off = traverse_util.flatten_dict(_to_pure_dict(out_off))
        flat_on = traverse_util.flatten_dict(_to_pure_dict(out_on))
        self.assertEqual(set(flat_off.keys()), set(flat_on.keys()))
        for k in flat_off:
          np.testing.assert_array_equal(np.asarray(flat_off[k]), np.asarray(flat_on[k]))

        if not debug:
          direct = conv_on._direct  # pylint: disable=protected-access
          cached_count = len(direct._compiled_aligned_target_free_groups)  # pylint: disable=protected-access
          self.assertEqual(cached_count, 3)  # gdn, gate, full_attn fused in cached aligned JITs
          # Repeated identical set_rollout_mesh_shapes preserves caches; second convert reuses them.
          conv_on.set_rollout_mesh_shapes(rollout_mesh_shapes, replicate_max_bytes=2048)
          self.assertEqual(
              len(direct._compiled_aligned_target_free_groups), cached_count  # pylint: disable=protected-access
          )
          conv_on.convert(src_tree, target_state=None)
          self.assertEqual(
              len(direct._compiled_aligned_target_free_groups), cached_count  # pylint: disable=protected-access
          )
          # Disabling clears caches and restores original trainer shardings.
          conv_on.set_rollout_mesh_shapes(None)
          self.assertEqual(direct._compiled_aligned_target_free_groups, {})  # pylint: disable=protected-access
          out_reset = conv_on.convert(src_tree, target_state=None)
          self.assertEqual(_mesh_shape(out_reset["base"]["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (4, 1))

    # 3. ShapeDtypeStruct preserves aligned sharding even across fp32 -> bf16 cast.
    abstract_src = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), src_tree)
    conv_abs = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
    conv_abs.set_rollout_mesh_shapes(rollout_mesh_shapes, replicate_max_bytes=2048)
    out_abs = conv_abs.convert(abstract_src, target_state=None)
    self.assertEqual(_mesh_shape(out_abs["base"]["token_embedder"]["embedding"]), (4, 1))
    self.assertEqual(_mesh_shape(out_abs["base"]["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))

    # 4. Mixed per-target rollout mesh shapes in one scanned group use per-target fallback.
    mixed_shapes = {"decoder.layers.0.gdn.in_proj_qkvz.kernel": [1, 2]}
    conv_mixed = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
    conv_mixed.set_rollout_mesh_shapes(mixed_shapes, replicate_max_bytes=2048)
    out_mixed = conv_mixed.convert(src_tree, target_state=None)
    self.assertEqual(_mesh_shape(out_mixed["base"]["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))
    self.assertEqual(_mesh_shape(out_mixed["base"]["decoder"]["layers_1"]["gdn"]["in_proj_qkvz"]["kernel"]), (4, 1))

    # 5. Nested-scan local_layers (cycle=2) and non-FP8 fuse_moe align cleanly.
    nested_cfg = _config(
        num_decoder_layers=4,
        inhomogeneous_layer_cycle_interval=2,
        param_scan_axis=1,
        prefuse_moe_weights=True,
        fp8_moe=False,
        rollout_weight_dtype="bfloat16",
    )
    nested_src = {
        "base": {
            "decoder": {
                "layers": {
                    "local_layers": {
                        "gdn": {
                            "kernel": _put(
                                jnp.arange(64 * 2 * 1 * 32, dtype=jnp.float32).reshape(64, 2, 1, 32),
                                pspec(("fsdp", "expert"), None, None, None),
                            ),
                        },
                    },
                    "global_layer": {
                        "moe": {
                            "wi_0": _put(
                                jnp.arange(8 * 2 * 8 * 8, dtype=jnp.float32).reshape(8, 2, 8, 8),
                                pspec("expert", None, None, "fsdp"),
                            ),
                            "wi_1": _put(
                                jnp.arange(8 * 2 * 8 * 8, dtype=jnp.float32).reshape(8, 2, 8, 8),
                                pspec("expert", None, None, "fsdp"),
                            ),
                        },
                    },
                },
            },
        },
    }
    nested_shapes = {
        "decoder.layers.0.gdn.kernel": [1, 2],
        "decoder.layers.2.gdn.kernel": [1, 2],
        "decoder.layers.1.moe.wi": [2, 1, 1],
        "decoder.layers.3.moe.wi": [2, 1, 1],
    }
    conv_nested = WeightConverter(config=nested_cfg, tp=1, rollout_backend="maxtext", fp8_moe=False)
    conv_nested.set_rollout_mesh_shapes(nested_shapes, replicate_max_bytes=2048)
    out_nested = conv_nested.convert(nested_src, target_state=None)
    self.assertEqual(_mesh_shape(out_nested["base"]["decoder"]["layers_0"]["gdn"]["kernel"]), (2, 2))
    self.assertEqual(_mesh_shape(out_nested["base"]["decoder"]["layers_2"]["gdn"]["kernel"]), (2, 2))
    self.assertEqual(_mesh_shape(out_nested["base"]["decoder"]["layers_1"]["moe"]["wi"]), (4, 1, 1))
    self.assertEqual(_mesh_shape(out_nested["base"]["decoder"]["layers_3"]["moe"]["wi"]), (4, 1, 1))

    # 6. Single-device mesh returns None when dst requires sharding > 1.
    single_mesh = pytypes.SimpleNamespace(axis_names=("data",), shape={"data": 1})
    self.assertIsNone(_compute_aligned_pspec((16, 16), 2, (1, 4), single_mesh))
    self.assertEqual(
        _compute_aligned_pspec((16, 16), 2, (1, 1), single_mesh),
        jax.sharding.PartitionSpec(None, None),
    )

    # 7. Validation errors on WeightConverter (including torchax rule mode).
    rule_conv = WeightConverter(rules=[Rule(["a"], "b")], tp=1)
    rule_conv.set_rollout_mesh_shapes({"a": [1, 2]})
    with self.assertRaisesRegex(ValueError, "replicate_max_bytes"):
      rule_conv.set_rollout_mesh_shapes({"a": [1, 2]}, replicate_max_bytes=-1)
    with self.assertRaisesRegex(ValueError, "Rollout mesh shape dim"):
      rule_conv.set_rollout_mesh_shapes({"a": [0, 2]})

  def test_case_27_qwen35_397b_rollout_mesh_alignment_table(self):
    """Checks aligned trainer shard grids and TPU7x compact-tile relaxation across 397B weight shapes."""
    trainer_mesh = pytypes.SimpleNamespace(
        axis_names=("data", "stage", "fsdp", "context", "expert"),
        shape={"data": 1, "stage": 1, "fsdp": 32, "context": 4, "expert": 2},
    )
    groups = [
        ("wo_scale", (512, 1, 4096), 4, (8, 1, 1), (8, 1, 1)),
        ("gate.kernel", (4096, 512), 2, (1, 1), (1, 1)),
        ("shared_expert_gate.kernel", (4096, 1), 2, (1, 1), (1, 1)),
        ("shared_expert.wi_0_1", (4096, 1024), 2, (1, 8), (1, 8)),
        ("shared_expert.wo.kernel", (1024, 4096), 2, (8, 1), (8, 1)),
        ("gdn.in_proj_qkvz.kernel", (4096, 20480), 2, (1, 8), (32, 8)),
        ("gdn.in_proj_ba.kernel", (4096, 128), 2, (1, 8), (1, 8)),
        ("gdn.out_proj.kernel", (8192, 4096), 2, (8, 1), (256, 1)),
        ("full_attn.query.kernel", (4096, 32, 512), 2, (1, 8, 1), (32, 8, 1)),
        # Guarded against XLA TPU7x compact-tile bitcast bug on bf16[*,1,256]: relaxes axis -2 from 8 -> 4.
        ("full_attn.key_value.kernel", (4096, 8, 256), 2, (1, 8, 1), (64, 4, 1)),
        ("full_attn.out.kernel", (8192, 4096), 2, (8, 1), (256, 1)),
        ("token_embedder.embedding", (248320, 4096), 2, (8, 1), (256, 1)),
        ("decoder.logits_dense.kernel", (4096, 248320), 2, (1, 8), (32, 8)),
        ("wi_scale", (512, 1, 2048), 4, (8, 1, 1), (8, 1, 1)),
        ("replicated_1d_conv", (4096,), 2, (1,), (1,)),
    ]

    for name, shape, itemsize, dst, expected_aligned in groups:
      with self.subTest(group=name):
        pspec = _compute_aligned_pspec(shape, itemsize, dst, trainer_mesh, replicate_max_bytes=16 * 1024 * 1024)
        self.assertIsNotNone(pspec)
        got_mesh = _pspec_mesh_shape(pspec, trainer_mesh, len(shape))
        self.assertEqual(got_mesh, expected_aligned)
        self.assertFalse(_triggers_tpu_compact_tile_bitcast_bug(shape, itemsize, got_mesh))

    # Small-tensor relaxation keeps shard[-2] >= 2; shape[-2] == 1 returns None.
    kv_small = _compute_aligned_pspec((4096, 8, 256), 2, (1, 8, 1), trainer_mesh, replicate_max_bytes=32 * 1024 * 1024)
    self.assertEqual(_pspec_mesh_shape(kv_small, trainer_mesh, 3), (1, 4, 1))
    self.assertIsNone(
        _compute_aligned_pspec((4096, 1, 256), 2, (1, 1, 1), trainer_mesh, replicate_max_bytes=16 * 1024 * 1024)
    )

  def test_case_28_rollout_mesh_alignment_explicit_mesh(self):
    """Explicit-sharded meshes reshard via jax.sharding.reshard without assertion failures."""
    if jax.device_count() < 4:
      self.skipTest("needs 4 devices; set XLA_FLAGS=--xla_force_host_platform_device_count=8")
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    explicit_mesh = jax.sharding.Mesh(
        devices,
        ("fsdp", "expert"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    pspec = jax.sharding.PartitionSpec

    def _put(arr, spec):
      return jax.device_put(arr, jax.sharding.NamedSharding(explicit_mesh, spec))

    def _mesh_shape(leaf):
      arr = getattr(leaf, "value", leaf)
      local = arr.sharding.shard_shape(arr.shape)
      return tuple(int(g // s) for g, s in zip(arr.shape, local))

    cfg = _config(
        num_decoder_layers=2,
        inhomogeneous_layer_cycle_interval=1,
        param_scan_axis=1,
        prefuse_moe_weights=False,
        fp8_moe=False,
        rollout_weight_dtype="bfloat16",
    )
    src_tree = {
        "base": {
            "token_embedder": {
                "embedding": _put(
                    jnp.arange(64 * 32, dtype=jnp.float32).reshape(64, 32),
                    pspec(None, ("fsdp", "expert")),
                ),
            },
            "decoder": {
                "layers": {
                    "gdn": {
                        "in_proj_qkvz": {
                            "kernel": _put(
                                jnp.arange(64 * 2 * 32, dtype=jnp.float32).reshape(64, 2, 32),
                                pspec(("fsdp", "expert"), None, None),
                            ),
                        },
                    },
                    "gate": {
                        "kernel": _put(
                            jnp.arange(16 * 2 * 8, dtype=jnp.float32).reshape(16, 2, 8),
                            pspec(("fsdp", "expert"), None, None),
                        ),
                    },
                },
            },
        },
    }
    rollout_mesh_shapes = {
        "model.token_embedder.embedding": [2, 1],
        "decoder.layers.0.gdn.in_proj_qkvz.kernel": [1, 2],
        "decoder.layers.1.gdn.in_proj_qkvz.kernel": [1, 2],
        "decoder.layers.0.gate.kernel": [1, 1],
        "decoder.layers.1.gate.kernel": [1, 1],
    }

    with jax.set_mesh(explicit_mesh):
      conv_off = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
      out_off = conv_off.convert(src_tree, target_state=None)
      flat_off = traverse_util.flatten_dict(_to_pure_dict(out_off))

      for debug in (False, True):
        with self.subTest(debug=debug):
          conv_on = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False, debug=debug)
          conv_on.set_rollout_mesh_shapes(rollout_mesh_shapes, replicate_max_bytes=2048)
          out_on = conv_on.convert(src_tree, target_state=None)
          on_base = out_on["base"]
          self.assertEqual(_mesh_shape(on_base["token_embedder"]["embedding"]), (4, 1))
          for layer_idx in range(2):
            layer = on_base["decoder"][f"layers_{layer_idx}"]
            self.assertEqual(_mesh_shape(layer["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))
            self.assertEqual(_mesh_shape(layer["gate"]["kernel"]), (1, 1))
          flat_on = traverse_util.flatten_dict(_to_pure_dict(out_on))
          self.assertEqual(set(flat_off.keys()), set(flat_on.keys()))
          for k in flat_off:
            np.testing.assert_array_equal(np.asarray(flat_off[k]), np.asarray(flat_on[k]))

      # Mixed per-target fallback also uses _jit_reshard on explicit meshes.
      conv_mixed = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
      conv_mixed.set_rollout_mesh_shapes({"decoder.layers.0.gdn.in_proj_qkvz.kernel": [1, 2]}, replicate_max_bytes=2048)
      out_mixed = conv_mixed.convert(src_tree, target_state=None)
      self.assertEqual(_mesh_shape(out_mixed["base"]["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))
      self.assertEqual(_mesh_shape(out_mixed["base"]["decoder"]["layers_1"]["gdn"]["in_proj_qkvz"]["kernel"]), (4, 1))

    # Outside `set_mesh`, explicit-mesh arrays still reshard cleanly via NamedSharding's concrete mesh.
    conv_no_ctx = WeightConverter(config=cfg, rollout_backend="maxtext", fp8_moe=False)
    conv_no_ctx.set_rollout_mesh_shapes(rollout_mesh_shapes, replicate_max_bytes=2048)
    out_no_ctx = conv_no_ctx.convert(src_tree, target_state=None)
    self.assertEqual(_mesh_shape(out_no_ctx["base"]["token_embedder"]["embedding"]), (4, 1))
    self.assertEqual(_mesh_shape(out_no_ctx["base"]["decoder"]["layers_0"]["gdn"]["in_proj_qkvz"]["kernel"]), (2, 2))
    self.assertEqual(_mesh_shape(out_no_ctx["base"]["decoder"]["layers_0"]["gate"]["kernel"]), (1, 1))

  def test_case_29_bf16_trainer_to_fp4_moe_rollout(self):
    """Tests BF16 trainer to FP4 MoE rollout (per-channel and K-block) and parity with FP4 fake quantization."""
    for k_blocks in (1, 2):
      with self.subTest(k_blocks=k_blocks):
        source = _source_tree(True)
        target = _target_tree(fused=True)
        for layer in range(NUM_LAYERS):
          moe = target["decoder"][f"layers_{layer}"]["moe_block"]
          moe["wi"] = jnp.zeros((EXPERTS, EMB, MOE_DIM * 2), dtype=jnp.float4_e2m1fn)
          moe["wi_scale"] = jnp.ones((EXPERTS, k_blocks, MOE_DIM * 2), dtype=jnp.float32)
          moe["wo"] = jnp.zeros((EXPERTS, MOE_DIM, EMB), dtype=jnp.float4_e2m1fn)
          moe["wo_scale"] = jnp.ones((EXPERTS, k_blocks, EMB), dtype=jnp.float32)

        converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp4_moe=True)
        out = converter.convert(source, target)

        wi_q = out["decoder"]["layers_0"]["moe_block"]["wi"].value
        wi_s = out["decoder"]["layers_0"]["moe_block"]["wi_scale"].value
        wo_q = out["decoder"]["layers_0"]["moe_block"]["wo"].value
        wo_s = out["decoder"]["layers_0"]["moe_block"]["wo_scale"].value
        self.assertEqual(wi_q.dtype, jnp.float4_e2m1fn)
        self.assertEqual(wo_q.dtype, jnp.float4_e2m1fn)
        self.assertEqual(wi_s.shape, (EXPERTS, k_blocks, MOE_DIM * 2))
        self.assertEqual(wo_s.shape, (EXPERTS, k_blocks, EMB))

        # Exact parity between the trainer FP4 fake-quantized weight and the rollout dequantized weight
        src_wo = jnp.take(source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["wo"], 0, axis=SCAN_AXIS).astype(
            jnp.bfloat16
        )
        block_size = None if k_blocks == 1 else (MOE_DIM // k_blocks)
        fake_q_wo = quantizations.fake_quantize_weight_per_channel(
            src_wo, weight_dtype=jnp.float4_e2m1fn, block_size=block_size
        )
        rollout_deq_wo = quantizations.dequantize_weight(wo_q, wo_s, compute_dtype=jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(rollout_deq_wo), np.asarray(fake_q_wo))

  def test_case_30_rejects_fp8_and_fp4_moe_together(self):
    """FP8 and FP4 MoE quantization cannot both be on: each expert group holds one format."""
    with self.assertRaisesRegex(ValueError, "Cannot enable both fp8_moe and fp4_moe"):
      MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp8_moe=True, fp4_moe=True)
    # From the config: trainer FP8 (fp8_moe) with an FP4 rollout.
    with self.assertRaisesRegex(ValueError, "Cannot enable both fp8_moe and fp4_moe"):
      MaxTextToMaxTextConverter(_config(fp8_moe=True, rollout_moe_dtype="fp4"), moe_fused_layout=MoEFusedLayout.CONCAT)
    # An explicit fp8_moe=True override against an FP4 rollout config, on the WeightConverter facade.
    with self.assertRaisesRegex(ValueError, "Cannot enable both fp8_moe and fp4_moe"):
      weight_converter.WeightConverter(config=_config(rollout_moe_dtype="fp4"), rollout_backend="maxtext", fp8_moe=True)
    with self.assertRaisesRegex(ValueError, "Cannot enable both fp8_moe and fp4_moe"):
      _group_plan([], fp8_moe=True, fp4_moe=True)

  def test_case_31_rejects_dtype_mismatch_with_target(self):
    """An FP4 converter against an FP8 rollout target fails loudly instead of writing float4 weights."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = jnp.zeros((EXPERTS, EMB, MOE_DIM * 2), dtype=jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = jnp.zeros((EXPERTS, MOE_DIM, EMB), dtype=jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp4_moe=True)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "Dtype mismatch after conversion"):
      converter.convert(source, target)

  def test_case_32_rejects_scale_blocks_not_dividing_k(self):
    """A rollout FP4 scale whose K-block count does not divide K is rejected rather than truncated."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = jnp.zeros((EXPERTS, EMB, MOE_DIM * 2), dtype=jnp.float4_e2m1fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, EMB - 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = jnp.zeros((EXPERTS, MOE_DIM, EMB), dtype=jnp.float4_e2m1fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, MOE_DIM - 1, EMB), dtype=jnp.float32)
    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp4_moe=True)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "do not evenly divide"):
      converter.convert(source, target)

  def test_case_33_target_free_fp4_moe_conversion(self):
    """Tests target-free WeightConverter with rollout_moe_dtype='fp4' (per-channel and K-block)."""
    for moe_block_size, expected_wi_k, expected_wo_k in ((None, 1, 1), (2, EMB // 2, MOE_DIM // 2)):
      with self.subTest(moe_block_size=moe_block_size):
        cfg = _config(
            inhomogeneous_layer_cycle_interval=CYCLE,
            num_decoder_layers=NUM_LAYERS,
            prefuse_moe_weights=True,
            rollout_moe_dtype="fp4",
            moe_weight_block_size=moe_block_size,
        )
        source = _source_tree(True)
        converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext")
        self.assertTrue(converter.fp4_moe)
        out = converter.convert(source, target_state=None)
        out_root = out["base"] if "base" in out else out
        moe_0 = out_root["decoder"]["layers_0"]["moe_block"]
        wi = getattr(moe_0["wi"], "value", moe_0["wi"])
        wi_scale = getattr(moe_0["wi_scale"], "value", moe_0["wi_scale"])
        wo = getattr(moe_0["wo"], "value", moe_0["wo"])
        wo_scale = getattr(moe_0["wo_scale"], "value", moe_0["wo_scale"])
        self.assertEqual(wi.dtype, jnp.float4_e2m1fn)
        self.assertEqual(wo.dtype, jnp.float4_e2m1fn)
        self.assertEqual(wi_scale.shape, (EXPERTS, expected_wi_k, MOE_DIM * 2))
        self.assertEqual(wo_scale.shape, (EXPERTS, expected_wo_k, EMB))


def _leaf(tree, *path):
  """The array at `path` in a converted tree, unwrapping nnx.Param."""
  node = tree
  for key in path:
    node = node[key]
  return getattr(node, "value", node)


def _layer_slice(source, slot, *path, block=0):
  """Block `block` of the scanned trainer leaf `layers.layer_{slot}.<path>`."""
  return jnp.take(_leaf(source["base"]["decoder"]["layers"][f"layer_{slot}"], *path), block, axis=SCAN_AXIS)


class Fp8FullRolloutConversionTest(unittest.TestCase):
  """`rollout_fp8_full`: FP8 DenseGeneral kernels with a `kernel_scale`, on top of the FP8 routed-MoE experts."""

  def _source(self):
    source = _source_tree(True)
    source["base"]["decoder"]["logits_dense"] = {"kernel": _arr(EMB, 16, offset=700)}
    source["base"]["decoder"]["proj"] = {"kernel": _arr(EMB, 16, offset=900)}
    return source

  def _assert_dequantizes_to(self, q_w, scale, want):
    self.assertEqual(q_w.dtype, jnp.float8_e4m3fn)
    deq = quantizations.dequantize_weight(q_w, scale, compute_dtype=jnp.float32)
    want = np.asarray(jnp.asarray(want).astype(jnp.bfloat16).astype(jnp.float32))
    np.testing.assert_allclose(np.asarray(deq), want, rtol=1 / 16, atol=float(np.abs(want).max()) * 2**-9)

  def test_bf16_trainer_to_fp8_full_rollout_target(self):
    """Each rollout `kernel_scale` (per-tensor, block-wise, per-channel) gets an FP8 kernel quantized to its shape."""
    source = self._source()
    target = _target_tree(fused=True)
    target["decoder"]["logits_dense"] = {"kernel": _arr(EMB, 16)}
    target["decoder"]["proj"] = {
        "kernel": jnp.zeros((EMB, 16), jnp.float8_e4m3fn),
        "kernel_scale": jnp.ones((1, 16), jnp.float32),
    }
    for layer in range(NUM_LAYERS):
      block = target["decoder"][f"layers_{layer}"]
      moe = block["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
      if layer % CYCLE == CYCLE - 1:
        block["self_attention"]["query"] = {
            "kernel": jnp.zeros((EMB, 2, 4), jnp.float8_e4m3fn),
            "kernel_scale": jnp.ones((), jnp.float32),
        }
      else:
        block["linear_attention"]["conv"] = {
            "kernel": jnp.zeros((EMB, 1, 4), jnp.float8_e4m3fn),
            "kernel_scale": jnp.ones((2, 1, 2), jnp.float32),
        }

    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp8_full=True)
    self.assertTrue(converter.fp8_moe)  # `fp8_full` implies FP8 routed experts.
    out = converter.convert(source, target)

    layer_7 = out["decoder"]["layers_7"]  # Slot 3, block 1.
    self.assertEqual(_leaf(layer_7, "self_attention", "query", "kernel_scale").shape, ())
    self._assert_dequantizes_to(
        _leaf(layer_7, "self_attention", "query", "kernel"),
        _leaf(layer_7, "self_attention", "query", "kernel_scale"),
        _layer_slice(source, 3, "self_attention", "query", "kernel", block=1),
    )
    q_w, scale = quantizations.quantize_weight_for_scale(
        _layer_slice(source, 1, "linear_attention", "conv", "kernel").astype(jnp.bfloat16), (2, 1, 2)
    )
    np.testing.assert_array_equal(
        np.asarray(_leaf(out, "decoder", "layers_1", "linear_attention", "conv", "kernel").astype(jnp.float32)),
        np.asarray(q_w.astype(jnp.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(_leaf(out, "decoder", "layers_1", "linear_attention", "conv", "kernel_scale")), np.asarray(scale)
    )
    # Unscanned (`identity`) kernel with a per-channel scale.
    self._assert_dequantizes_to(
        _leaf(out, "decoder", "proj", "kernel"),
        _leaf(out, "decoder", "proj", "kernel_scale"),
        source["base"]["decoder"]["proj"]["kernel"],
    )
    # Routed experts use the FP8 MoE path's per-channel scales.
    moe_0 = out["decoder"]["layers_0"]["moe_block"]
    self.assertEqual(_leaf(moe_0, "wo_scale").shape, (EXPERTS, 1, EMB))
    self._assert_dequantizes_to(_leaf(moe_0, "wo"), _leaf(moe_0, "wo_scale"), _layer_slice(source, 0, "moe_block", "wo"))
    # Leaves without a rollout scale keep their (high-precision) values.
    np.testing.assert_array_equal(
        np.asarray(_leaf(out, "decoder", "logits_dense", "kernel")),
        np.asarray(source["base"]["decoder"]["logits_dense"]["kernel"]),
    )
    np.testing.assert_array_equal(
        np.asarray(_leaf(moe_0, "gate", "kernel")), np.asarray(_layer_slice(source, 0, "moe_block", "gate", "kernel"))
    )

  def test_bf16_trainer_to_fp8_full_rollout_with_fused_shared_expert_wi(self):
    """#6043 x #6044: a BF16 trainer's split shared_expert wi_0/wi_1 -> the FP8 rollout's fused wi + kernel_scale."""
    source = _source_tree(True)
    target = _target_tree(fused=True)
    for slot in range(CYCLE):
      base = (slot + 1) * 2000
      source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]["shared_expert"] = {
          "wi_0": {"kernel": _scanned(EMB, MOE_DIM, offset=base)},
          "wi_1": {"kernel": _scanned(EMB, MOE_DIM, offset=base + 20)},
          "wo": {"kernel": _scanned(MOE_DIM, EMB, offset=base + 40)},
      }
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
      moe["shared_expert"] = {
          "wi": {"kernel": jnp.zeros((EMB, 2, MOE_DIM), jnp.float8_e4m3fn), "kernel_scale": jnp.ones((1, 2, MOE_DIM))},
          "wo": {"kernel": jnp.zeros((MOE_DIM, EMB), jnp.float8_e4m3fn), "kernel_scale": jnp.ones((1, EMB))},
      }
    src_se = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["shared_expert"]
    want_wi = jnp.stack(
        [jnp.take(src_se["wi_0"]["kernel"], 1, axis=SCAN_AXIS), jnp.take(src_se["wi_1"]["kernel"], 1, axis=SCAN_AXIS)],
        axis=-2,
    )
    # The trainer keeps fused_mlp=False; with a target state the rollout's fused layout decides.
    for prefuse in (False, True):
      with self.subTest(prefuse_moe_weights=prefuse):
        converter = MaxTextToMaxTextConverter(
            _config(fused_mlp=False, prefuse_moe_weights=prefuse), moe_fused_layout=MoEFusedLayout.CONCAT, fp8_full=True
        )
        out = converter.convert(source, target)
        se = out["decoder"]["layers_4"]["moe_block"]["shared_expert"]  # Slot 0, block 1.
        self.assertEqual(_leaf(se, "wi", "kernel_scale").shape, (1, 2, MOE_DIM))
        self._assert_dequantizes_to(_leaf(se, "wi", "kernel"), _leaf(se, "wi", "kernel_scale"), want_wi)
        self._assert_dequantizes_to(
            _leaf(se, "wo", "kernel"),
            _leaf(se, "wo", "kernel_scale"),
            jnp.take(src_se["wo"]["kernel"], 1, axis=SCAN_AXIS),
        )

  def test_fp8_full_quantizes_fused_unscanned_mlp_wi(self):
    """An unscanned MlpBlock (`mtp_block`) of a BF16 trainer -> the FP8 rollout's fused wi + kernel_scale."""
    wi_0, wi_1 = _arr(EMB, MOE_DIM), _arr(EMB, MOE_DIM, offset=100)
    want_wi = jnp.stack([wi_0, wi_1], axis=-2)
    source = self._source()
    source["base"]["mtp_block"] = {"mlp": {"wi_0": {"kernel": wi_0}, "wi_1": {"kernel": wi_1}}}

    # Target-free: the rollout opts in with rollout_fused_mlp.
    cfg = _config(prefuse_moe_weights=True, rollout_fp8_full=True, rollout_fused_mlp=True)
    out = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext").convert(source, target_state=None)
    mlp = (out["base"] if "base" in out else out)["mtp_block"]["mlp"]
    self.assertEqual(set(mlp), {"wi"})
    self.assertEqual(_leaf(mlp, "wi", "kernel").dtype, jnp.float8_e4m3fn)
    # Per-branch scales, as `MlpBlock.fuse_wi_weights` stacks them on the rollout.
    self.assertEqual(_leaf(mlp, "wi", "kernel_scale").shape, (1, 2, 1))
    self._assert_dequantizes_to(_leaf(mlp, "wi", "kernel"), _leaf(mlp, "wi", "kernel_scale"), want_wi)

    # With a target state: the rollout's fused wi and per-tensor kernel_scale decide.
    source = _source_tree(True)
    source["base"]["mtp_block"] = {"mlp": {"wi_0": {"kernel": wi_0}, "wi_1": {"kernel": wi_1}}}
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):  # rollout_fp8_full also quantizes the routed experts.
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
    target["mtp_block"] = {
        "mlp": {"wi": {"kernel": jnp.zeros((EMB, 2, MOE_DIM), jnp.float8_e4m3fn), "kernel_scale": jnp.ones(())}}
    }
    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT, fp8_full=True)
    mlp = converter.convert(source, target)["mtp_block"]["mlp"]
    self.assertEqual(_leaf(mlp, "wi", "kernel_scale").shape, ())
    self._assert_dequantizes_to(_leaf(mlp, "wi", "kernel"), _leaf(mlp, "wi", "kernel_scale"), want_wi)

  def test_target_free_fp8_full_quantizes_fused_shared_expert_wi(self):
    """Target-free #6043 x #6044: fused_mlp + rollout_fp8_full quantizes the fused wi with its own kernel_scale."""
    for block_size, wi_scale in ((None, ()), (2, (4, 1, 3))):
      with self.subTest(weight_block_size=block_size):
        source = self._source()
        for slot in range(CYCLE):
          base = (slot + 1) * 2000
          source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]["shared_expert"] = {
              "wi_0": {"kernel": _scanned(EMB, MOE_DIM, offset=base)},
              "wi_1": {"kernel": _scanned(EMB, MOE_DIM, offset=base + 20)},
              "wo": {"kernel": _scanned(MOE_DIM, EMB, offset=base + 40)},
          }
        cfg = _config(prefuse_moe_weights=True, rollout_fp8_full=True, fused_mlp=True, weight_block_size=block_size)
        out = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext").convert(source, target_state=None)
        out = out["base"] if "base" in out else out
        se = out["decoder"]["layers_4"]["moe_block"]["shared_expert"]  # Slot 0, block 1.
        src_se = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["shared_expert"]
        want_wi = jnp.stack(
            [
                jnp.take(src_se["wi_0"]["kernel"], 1, axis=SCAN_AXIS),
                jnp.take(src_se["wi_1"]["kernel"], 1, axis=SCAN_AXIS),
            ],
            axis=-2,
        )
        self.assertNotIn("wi_0", se)
        self.assertEqual(_leaf(se, "wi", "kernel").shape, (EMB, 2, MOE_DIM))
        self.assertEqual(_leaf(se, "wi", "kernel_scale").shape, wi_scale)
        self._assert_dequantizes_to(_leaf(se, "wi", "kernel"), _leaf(se, "wi", "kernel_scale"), want_wi)

  def test_target_free_follows_the_rollout_fused_wi_for_unfused_trainer(self):
    """Target-free, BF16 trainer with fused_mlp=False: fuse wi_0/wi_1 when the rollout adapter does.

    The adapter fuses MlpBlock wi only with the opt-in rollout_fused_mlp (`convert_utils.rollout_fuses_mlp_wi`),
    with or without prefuse_moe_weights (required for Qwen3.5 rollouts).
    """
    cases = (  # (flags, rollout_fp8_full, fused wi.kernel_scale shape: per-branch, like `fuse_wi_weights`)
        ({"prefuse_moe_weights": True, "rollout_fused_mlp": True}, False, None),
        ({"prefuse_moe_weights": True, "rollout_fused_mlp": True}, True, (1, 2, 1)),
        ({"prefuse_moe_weights": False, "rollout_fused_mlp": True}, True, (1, 2, 1)),
        ({"rollout_fused_mlp": True, "weight_block_size": 2}, True, (EMB // 2, 2, MOE_DIM // 2)),
    )
    for flags, fp8_full, scale_shape in cases:
      with self.subTest(**flags, rollout_fp8_full=fp8_full):
        source = self._source()
        for slot in range(CYCLE):
          base = (slot + 1) * 2000
          source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]["shared_expert"] = {
              "wi_0": {"kernel": _scanned(EMB, MOE_DIM, offset=base)},
              "wi_1": {"kernel": _scanned(EMB, MOE_DIM, offset=base + 20)},
              "wo": {"kernel": _scanned(MOE_DIM, EMB, offset=base + 40)},
          }
        cfg = _config(rollout_fp8_full=fp8_full, fused_mlp=False, **flags)
        out = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext").convert(source, target_state=None)
        out = out["base"] if "base" in out else out
        for layer in range(NUM_LAYERS):
          se = out["decoder"][f"layers_{layer}"]["moe_block"]["shared_expert"]
          # Same names as the fused rollout model: `wi.kernel` (+ `wi.kernel_scale`), no `wi_0`/`wi_1`.
          self.assertEqual(set(se["wi"]), {"kernel", "kernel_scale"} if fp8_full else {"kernel"})
          self.assertNotIn("wi_0", se)
          self.assertNotIn("wi_1", se)
        se = out["decoder"]["layers_4"]["moe_block"]["shared_expert"]  # Slot 0, block 1.
        src_se = source["base"]["decoder"]["layers"]["layer_0"]["moe_block"]["shared_expert"]
        want_wi = jnp.stack(
            [
                jnp.take(src_se["wi_0"]["kernel"], 1, axis=SCAN_AXIS),
                jnp.take(src_se["wi_1"]["kernel"], 1, axis=SCAN_AXIS),
            ],
            axis=-2,
        )
        if fp8_full:
          self.assertEqual(_leaf(se, "wi", "kernel_scale").shape, scale_shape)
          self._assert_dequantizes_to(_leaf(se, "wi", "kernel"), _leaf(se, "wi", "kernel_scale"), want_wi)
        else:
          np.testing.assert_array_equal(
              np.asarray(_leaf(se, "wi", "kernel"), np.float32), np.asarray(want_wi, np.float32)
          )

  def test_kernel_scale_target_without_fp8_full_raises(self):
    target = _target_tree(fused=True)
    target["decoder"]["layers_3"]["self_attention"]["query"]["kernel_scale"] = jnp.ones((), jnp.float32)
    converter = MaxTextToMaxTextConverter(_config(), moe_fused_layout=MoEFusedLayout.CONCAT)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "Set rollout_fp8_full"):
      converter.convert(_source_tree(True), target)

  def test_target_free_fp8_full_skips_unquantized_modules(self):
    """Target-free: kernels outside unquantized_modules (the FP8 defaults when it is empty) get a kernel_scale."""
    cases = (
        # Empty list: DEFAULT_FP8_UNQUANTIZED_MODULES keeps `gate` and `logits_dense` unquantized.
        ([], None, (), (), ("gate", "logits_dense")),
        ([], 2, (4, 1, 2), (4, 8), ("gate", "logits_dense")),
        # An explicit list replaces the defaults: `gate`/`logits_dense` are quantized.
        (["linear_attention"], None, (), (), ("conv",)),
    )
    for unquantized_modules, block_size, query_scale, proj_scale, unscaled in cases:
      with self.subTest(unquantized_modules=unquantized_modules, weight_block_size=block_size):
        cfg = _config(
            prefuse_moe_weights=True,
            rollout_fp8_full=True,
            unquantized_modules=unquantized_modules,
            weight_block_size=block_size,
        )
        source = self._source()
        converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext")
        self.assertTrue(converter.fp8_moe)
        out = converter.convert(source, target_state=None)
        out = out["base"] if "base" in out else out

        query = out["decoder"]["layers_3"]["self_attention"]["query"]
        self.assertEqual(_leaf(query, "kernel_scale").shape, query_scale)
        self._assert_dequantizes_to(
            _leaf(query, "kernel"),
            _leaf(query, "kernel_scale"),
            _layer_slice(source, 3, "self_attention", "query", "kernel"),
        )
        proj = out["decoder"]["proj"]
        self.assertEqual(_leaf(proj, "kernel_scale").shape, proj_scale)
        self._assert_dequantizes_to(
            _leaf(proj, "kernel"), _leaf(proj, "kernel_scale"), source["base"]["decoder"]["proj"]["kernel"]
        )
        moe_0 = out["decoder"]["layers_0"]["moe_block"]
        self.assertEqual(_leaf(moe_0, "wi").dtype, jnp.float8_e4m3fn)
        self.assertEqual(_leaf(moe_0, "wi_scale").shape, (EXPERTS, 1, MOE_DIM * 2))
        modules = {
            "conv": out["decoder"]["layers_0"]["linear_attention"]["conv"],
            "gate": moe_0["gate"],
            "logits_dense": out["decoder"]["logits_dense"],
        }
        for name, module in modules.items():
          # `conv` is an `nnx.Conv` by name: target-free conversion never gives it a kernel_scale.
          if name in unscaled or name == "conv":
            self.assertNotIn("kernel_scale", module, name)
            self.assertNotEqual(_leaf(module, "kernel").dtype, jnp.float8_e4m3fn, name)
          else:
            self.assertEqual(_leaf(module, "kernel").dtype, jnp.float8_e4m3fn, name)
            self.assertIn("kernel_scale", module, name)

  def test_prequantized_trainer_passes_weights_and_scales_through(self):
    """An FP8 trainer's weights and scales are copied, with (wi_0_scale, wi_1_scale) fused into wi_scale like wi."""
    source = _source_tree(True)
    for slot in range(CYCLE):
      block = source["base"]["decoder"]["layers"][f"layer_{slot}"]
      moe = block["moe_block"]
      for name, out_dim in (("wi_0", MOE_DIM), ("wi_1", MOE_DIM), ("wo", EMB)):
        moe[name] = (moe[name] % 7).astype(jnp.float8_e4m3fn)
        moe[f"{name}_scale"] = _scanned(EXPERTS, 1, out_dim, offset=slot * 100 + len(name)) * 0.01
      if slot == CYCLE - 1:
        query = block["self_attention"]["query"]
        query["kernel"] = (query["kernel"] % 5).astype(jnp.float8_e4m3fn)
        query["kernel_scale"] = _scanned(1, 2, 4, offset=slot)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      block = target["decoder"][f"layers_{layer}"]
      moe = block["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), dtype=jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), dtype=jnp.float32)
      if layer % CYCLE == CYCLE - 1:
        block["self_attention"]["query"] = {
            "kernel": jnp.zeros((EMB, 2, 4), jnp.float8_e4m3fn),
            "kernel_scale": jnp.ones((1, 2, 4), jnp.float32),
        }

    out = MaxTextToMaxTextConverter(_config(fp8_moe=True), moe_fused_layout=MoEFusedLayout.CONCAT).convert(source, target)

    def as_f32(x):
      return np.asarray(jnp.asarray(x).astype(jnp.float32))

    for layer, slot, block_idx in ((0, 0, 0), (7, 3, 1)):
      moe = out["decoder"][f"layers_{layer}"]["moe_block"]
      for name in ("wi", "wi_scale"):
        suffix = name[len("wi") :]
        halves = [_layer_slice(source, slot, "moe_block", f"{h}{suffix}", block=block_idx) for h in ("wi_0", "wi_1")]
        want = jnp.concatenate(halves, axis=-1)
        np.testing.assert_array_equal(as_f32(_leaf(moe, name)), as_f32(want), err_msg=f"layers_{layer}.{name}")
      for name in ("wo", "wo_scale"):
        np.testing.assert_array_equal(
            as_f32(_leaf(moe, name)), as_f32(_layer_slice(source, slot, "moe_block", name, block=block_idx))
        )
    query = out["decoder"]["layers_7"]["self_attention"]["query"]
    for name in ("kernel", "kernel_scale"):
      np.testing.assert_array_equal(
          as_f32(_leaf(query, name)), as_f32(_layer_slice(source, 3, "self_attention", "query", name, block=1))
      )

  def _prequantized_source(self, query_scale):
    """A pre-quantized FP8 trainer: FP8 MoE experts with per-channel scales and an FP8 attention `query`."""
    source = _source_tree(True)
    for slot in range(CYCLE):
      block = source["base"]["decoder"]["layers"][f"layer_{slot}"]
      moe = block["moe_block"]
      for name, out_dim in (("wi_0", MOE_DIM), ("wi_1", MOE_DIM), ("wo", EMB)):
        moe[name] = (moe[name] % 7).astype(jnp.float8_e4m3fn)
        moe[f"{name}_scale"] = _scanned(EXPERTS, 1, out_dim, offset=slot * 100 + len(name)) * 0.01
      if slot == CYCLE - 1:
        query = block["self_attention"]["query"]
        query["kernel"] = (query["kernel"] % 5).astype(jnp.float8_e4m3fn)
        query["kernel_scale"] = query_scale(slot)
    return source

  def test_scanned_per_tensor_scale_passes_through(self):
    """A scanned per-tensor `(num_blocks,)` scale is sliced on axis 0, not `param_scan_axis` (target and target-free)."""
    source = self._prequantized_source(lambda slot: jnp.asarray([0.5, 2.0], jnp.float32) * (slot + 1))
    target = _target_tree(fused=False)
    for layer in range(NUM_LAYERS):
      block = target["decoder"][f"layers_{layer}"]
      moe = block["moe_block"]
      for name, out_dim in (("wi_0", MOE_DIM), ("wi_1", MOE_DIM), ("wo", EMB)):
        moe[name] = moe[name].astype(jnp.float8_e4m3fn)
        moe[f"{name}_scale"] = jnp.ones((EXPERTS, 1, out_dim), jnp.float32)
      if layer % CYCLE == CYCLE - 1:
        block["self_attention"]["query"] = {
            "kernel": jnp.zeros((EMB, 2, 4), jnp.float8_e4m3fn),
            "kernel_scale": jnp.ones((), jnp.float32),
        }
    out = MaxTextToMaxTextConverter(_config(fp8_moe=True), moe_fused_layout=MoEFusedLayout.CONCAT).convert(source, target)
    out_tf = weight_converter.WeightConverter(config=_config(rollout_fp8_moe=True), rollout_backend="maxtext").convert(
        source, target_state=None
    )
    out_tf = out_tf["base"] if "base" in out_tf else out_tf
    for tree in (out, out_tf):
      for layer, want in ((3, 2.0), (7, 8.0)):  # Slot 3: blocks 0 and 1 of [0.5, 2.0] * 4.
        query = tree["decoder"][f"layers_{layer}"]["self_attention"]["query"]
        self.assertEqual(_leaf(query, "kernel").dtype, jnp.float8_e4m3fn)
        np.testing.assert_array_equal(np.asarray(_leaf(query, "kernel_scale")), np.float32(want))

  def test_target_free_prequantized_trainer_passes_through(self):
    """Target-free: a pre-quantized trainer keeps its FP8 weights and float32 scales; no scale is synthesized."""
    source = self._prequantized_source(lambda slot: _scanned(1, 2, 4, offset=slot))
    # A real FP8 trainer config: the quantized weight_dtype is not used as the cast target (config.dtype is).
    cfg = _config(rollout_fp8_full=True, weight_dtype="float8_e4m3fn")
    converter = weight_converter.WeightConverter(config=cfg, rollout_backend="maxtext")
    self.assertEqual(jnp.dtype(converter._direct.target_dtype), jnp.bfloat16)  # pylint: disable=protected-access
    streamed = list(converter.convert_streaming(source, target_state=None, groups_per_piece=64))
    self.assertTrue(streamed)
    out = converter.convert(source, target_state=None)
    out = out["base"] if "base" in out else out
    moe = out["decoder"]["layers_4"]["moe_block"]  # Slot 0, block 1.
    for name in ("wi_0", "wi_1", "wo"):
      self.assertEqual(_leaf(moe, name).dtype, jnp.float8_e4m3fn)
      np.testing.assert_array_equal(
          np.asarray(_leaf(moe, name).astype(jnp.float32)),
          np.asarray(_layer_slice(source, 0, "moe_block", name, block=1).astype(jnp.float32)),
      )
      self.assertEqual(_leaf(moe, f"{name}_scale").dtype, jnp.float32)
      want_scale = _layer_slice(source, 0, "moe_block", f"{name}_scale", block=1)
      np.testing.assert_array_equal(np.asarray(_leaf(moe, f"{name}_scale")), np.asarray(want_scale))
    query = out["decoder"]["layers_7"]["self_attention"]["query"]
    self.assertEqual(set(query), {"kernel", "kernel_scale"})
    np.testing.assert_array_equal(
        np.asarray(_leaf(query, "kernel_scale")),
        np.asarray(_layer_slice(source, 3, "self_attention", "query", "kernel_scale", block=1)),
    )
    # Fusing pre-quantized wi_0/wi_1 and their scales needs the rollout target state.
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "pass the rollout target_state"):
      weight_converter.WeightConverter(
          config=_config(rollout_fp8_full=True, prefuse_moe_weights=True), rollout_backend="maxtext"
      ).convert(source, target_state=None)

  def test_target_free_pads_prequantized_moe_scales(self):
    """Target-free: per-channel wi_0_scale/wi_1_scale are zero-padded like wi_0/wi_1; 1D per-expert scales are not."""
    source = self._prequantized_source(lambda slot: _scanned(1, 2, 4, offset=slot))
    padded = MOE_DIM + 2
    cfg = _config(rollout_fp8_moe=True, padded_base_moe_mlp_dim=padded)
    converter = MaxTextToMaxTextConverter(cfg)
    unrolled_shape = converter._unrolled_slice_shape  # pylint: disable=protected-access
    self.assertEqual(unrolled_shape((EXPERTS, NUM_BLOCKS), "a.wi_0_scale"), (EXPERTS,))
    self.assertEqual(unrolled_shape((EXPERTS, NUM_BLOCKS, 1, MOE_DIM), "a.wi_0_scale"), (EXPERTS, 1, padded))
    out = converter.convert(source, target_state=None)
    moe = (out["base"] if "base" in out else out)["decoder"]["layers_0"]["moe_block"]
    for name in ("wi_0", "wi_0_scale"):
      self.assertEqual(_leaf(moe, name).shape[-1], padded, name)
    scale = np.asarray(_leaf(moe, "wi_0_scale"))
    np.testing.assert_array_equal(scale[..., :MOE_DIM], np.asarray(_layer_slice(source, 0, "moe_block", "wi_0_scale")))
    np.testing.assert_array_equal(scale[..., MOE_DIM:], 0)

  def test_target_free_fp8_full_rejects_fp8_dense_per_channel(self):
    cfg = _config(rollout_fp8_full=True, fp8_dense_per_channel=True)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "pass the rollout target_state"):
      MaxTextToMaxTextConverter(cfg).convert(self._source(), target_state=None)

  def test_prequantized_scale_passthrough_edge_cases(self):
    """1D (per-expert) scales cannot fuse into a pre-fused wi_scale; padded split targets zero-pad the scales."""
    source = self._prequantized_source(lambda slot: _scanned(1, 2, 4, offset=slot))
    for slot in range(CYCLE):
      moe = source["base"]["decoder"]["layers"][f"layer_{slot}"]["moe_block"]
      for name in ("wi_0", "wi_1"):
        moe[f"{name}_scale"] = _scanned(EXPERTS, offset=slot)
    target = _target_tree(fused=True)
    for layer in range(NUM_LAYERS):
      moe = target["decoder"][f"layers_{layer}"]["moe_block"]
      moe["wi"] = moe["wi"].astype(jnp.float8_e4m3fn)
      moe["wi_scale"] = jnp.ones((EXPERTS, 1, MOE_DIM * 2), jnp.float32)
    with self.assertRaisesRegex(weight_converter.ConversionPlanError, "needs per-channel or block-wise"):
      MaxTextToMaxTextConverter(_config(fp8_moe=True), moe_fused_layout=MoEFusedLayout.CONCAT).convert(source, target)

    # Padded split rollout experts: weights and their per-channel scales are zero-padded alike.
    source = self._prequantized_source(lambda slot: _scanned(1, 2, 4, offset=slot))
    padded = MOE_DIM + 2
    target = _target_tree(fused=False, wo_intermediate=padded)
    for layer in range(NUM_LAYERS):
      block = target["decoder"][f"layers_{layer}"]
      moe = block["moe_block"]
      for name in ("wi_0", "wi_1"):
        moe[name] = jnp.zeros((EXPERTS, EMB, padded), jnp.float8_e4m3fn)
        moe[f"{name}_scale"] = jnp.ones((EXPERTS, 1, padded), jnp.float32)
      moe["wo"] = moe["wo"].astype(jnp.float8_e4m3fn)
      moe["wo_scale"] = jnp.ones((EXPERTS, 1, EMB), jnp.float32)
      if layer % CYCLE == CYCLE - 1:
        block["self_attention"]["query"] = {
            "kernel": jnp.zeros((EMB, 2, 4), jnp.float8_e4m3fn),
            "kernel_scale": jnp.ones((1, 2, 4), jnp.float32),
        }
    out = MaxTextToMaxTextConverter(_config(fp8_moe=True), moe_fused_layout=MoEFusedLayout.CONCAT).convert(source, target)
    scale = np.asarray(_leaf(out, "decoder", "layers_0", "moe_block", "wi_0_scale"))
    self.assertEqual(scale.shape, (EXPERTS, 1, padded))
    np.testing.assert_array_equal(scale[..., :MOE_DIM], np.asarray(_layer_slice(source, 0, "moe_block", "wi_0_scale")))
    np.testing.assert_array_equal(scale[..., MOE_DIM:], 0)


class Fp8FullRealTrainerStateTest(unittest.TestCase):
  """`rollout_fp8_full` target-free conversion of a real (abstract) Qwen3.5 trainer parameter state.

  Uses the trainer's own key structure (`nnx.state(model, nnx.Param)` of a scanned Qwen3-Next model with nested
  `local_layers` / `global_layer` cycle slots), not a hand-written dict.
  """

  def test_qwen3_5_trainer_state_gets_every_dense_kernel_scale(self):
    config = pyconfig.initialize(
        ["", get_test_config_path()],
        model_name="qwen3.5-35b-a3b",
        override_model_config=True,
        run_name="fp8_full_real_trainer_state_test",
        base_emb_dim=32,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=1,
        head_dim=16,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        shared_experts=1,
        gdn_key_head_dim=8,
        gdn_value_head_dim=8,
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_chunk_size=4,
        base_num_decoder_layers=8,
        num_decoder_layers=8,
        max_target_length=8,
        per_device_batch_size=1.0,
        use_mrope=False,
        scan_layers=True,
        sparse_matmul=True,
        attention="dot_product",
        dtype="bfloat16",
        weight_dtype="float32",
        rollout_weight_dtype="bfloat16",
        prefuse_moe_weights=True,
        rollout_fused_mlp=True,
        rollout_fp8_full=True,
        enable_checkpointing=False,
    )
    _, model = model_creation_utils.create_nnx_abstract_model(config)
    params = nnx.state(model, nnx.Param)
    converter = WeightConverter(config=config, rollout_backend="maxtext", prefuse_moe_weights=True)
    out = converter.convert(params, target_state=None)
    out = out["base"] if "base" in out else out
    flat = {".".join(map(str, k)): v for k, v in traverse_util.flatten_dict(_to_pure_dict(out)).items()}

    gdn = ("attention.in_proj_qkvz", "attention.out_proj")
    full_attention = tuple(f"attention.attention.{name}" for name in ("query", "key", "value", "out"))
    # rollout_fused_mlp: the rollout adapter fuses the shared expert's wi_0/wi_1, so the converter does too.
    shared_expert = ("mlp.shared_expert.wi", "mlp.shared_expert.wo")
    unquantized = ("attention.in_proj_ba", "attention.conv1d", "mlp.routed_experts.gate", "mlp.shared_expert_gate")
    for layer in range(config.num_decoder_layers):
      prefix = f"decoder.layers_{layer}."
      dense = (full_attention if layer % 4 == 3 else gdn) + shared_expert
      for module in dense:
        with self.subTest(layer=layer, module=module):
          self.assertEqual(flat[prefix + module + ".kernel"].dtype, jnp.float8_e4m3fn)
          self.assertIn(prefix + module + ".kernel_scale", flat)
      for module in unquantized if layer % 4 != 3 else unquantized[2:]:
        with self.subTest(layer=layer, module=module):
          self.assertNotIn(prefix + module + ".kernel_scale", flat)
      self.assertIn(prefix + "mlp.routed_experts.wi_scale", flat)
      self.assertNotIn(prefix + "mlp.shared_expert.wi_0.kernel", flat)
    self.assertNotIn("decoder.logits_dense.kernel_scale", flat)


if __name__ == "__main__":
  unittest.main()
