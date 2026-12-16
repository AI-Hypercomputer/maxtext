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

"""Parity, scan/remat, sharding, EP, and loop tests for m3 Kimi-K3.

`KimiK3ComparisonTest` copies weights from legacy MaxText Kimi-K3
(`use_m3_model=False`) into m3 Kimi-K3 (`use_m3_model=True`) on a 13-layer
hybrid stack (prefix 0..3 with dense Layer 0 KDA + MoE KDA + MoE NoPE MLA,
2 repeating `[KDA, KDA, KDA, MLA]` cycles over layers 4..11, and suffix MLA
layer 12, with AttnRes commits at layers 0, 4, 8, 12) and verifies identical
forward logits, loss, and per-parameter gradients across both `scan_layers=False`
and `scan_layers=True`, trailing padding, and non-zero `RouterBias`.

`KimiK3M3Test` covers m3-native capabilities: `apply_scan` / `unscan` /
`apply_remat`, parameter sharding across FSDP / TP / EP, zero expert-weight
all-gather under EP, `m3/train/loop.py`, FLOPs, vocab-tiling head, and
fail-closed config validation.
"""

import math
import re

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3 import models as m3_models
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.infra import quantization as m3_quant
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.kimi_k3.modeling_kimi_k3 import (
    KimiK3CycleBlock,
    KimiK3DecoderLayer,
    KimiK3Model,
    KimiK3Router,
    RouterBias,
)
from maxtext.m3.train import loop
from maxtext.models import kimi_k3_layout
from maxtext.utils import max_utils, model_creation_utils
from tests.utils import m3_test_utils

_MODEL = "kimi-k3"
_LEGACY_LAYER_RE = re.compile(r"layers_(\d+)")
_ALL_GATHER_OP_RE = re.compile(r"\ball-gather(?:-start)?\(")


def _legacy_to_m3_path(path: tuple, layout: kimi_k3_layout.KimiScanLayout) -> tuple:
  """Maps a legacy unscanned Kimi-K3 parameter path onto m3's unscanned cycle-grouped layout."""
  out: list = []
  for i, segment in enumerate(path):
    if i == 1 and path[0] == "decoder" and isinstance(segment, str):
      match = _LEGACY_LAYER_RE.fullmatch(segment)
      if match:
        layer_idx = int(match.group(1))
        if layout.num_blocks > 0 and layout.num_prefix <= layer_idx < layout.suffix_start:
          block_idx, sub_idx = divmod(layer_idx - layout.num_prefix, layout.cycle)
          out += ["layers", "layers", layout.num_prefix + block_idx, f"layers_{sub_idx}"]
        elif layout.num_blocks > 0 and layer_idx >= layout.suffix_start:
          child_idx = layout.num_prefix + layout.num_blocks + (layer_idx - layout.suffix_start)
          out += ["layers", "layers", child_idx]
        else:
          out += ["layers", "layers", layer_idx]
        continue
    if segment == "kernel" and out and out[-1] == "gate":
      out.append("linear")
    out.append(segment)
  return tuple(out)


def _legacy_params_as_m3(module: nnx.Module, layout: kimi_k3_layout.KimiScanLayout) -> dict[tuple, jax.Array]:
  """Returns `{m3_path: value}` for every `nnx.Param` of a legacy unscanned model or its gradients."""
  return {_legacy_to_m3_path(p, layout): v for p, v in m3_test_utils.flat_params(module).items()}


def _layout_for(cfg) -> kimi_k3_layout.KimiScanLayout:
  return kimi_k3_layout.kimi_scan_layout_from_spec(
      cfg.num_decoder_layers,
      cfg.full_attn_layers,
      cfg.first_num_dense_layers,
      cfg.inhomogeneous_layer_cycle_interval,
  )


def _copy_legacy_unscanned_to_m3(legacy: nnx.Module, m3: nnx.Module, layout: kimi_k3_layout.KimiScanLayout) -> None:
  """Copies every `nnx.Param` from legacy unscanned Kimi-K3 into m3 unscanned Kimi-K3."""
  legacy_params = nnx.to_flat_state(nnx.state(legacy, nnx.Param))
  nnx.update(m3, nnx.from_flat_state([(_legacy_to_m3_path(p, layout), v) for p, v in legacy_params]))


def _build_pair(mesh, **overrides):
  """Builds legacy and m3 Kimi-K3 from one config and copies legacy's weights into m3."""
  cfg_legacy = m3_test_utils.tiny_config(_MODEL, use_m3=False, **overrides)
  cfg_m3 = m3_test_utils.tiny_config(_MODEL, use_m3=True, **overrides)
  legacy = model_creation_utils.create_model(cfg_legacy, mesh, rngs=nnx.Rngs(42))
  m3 = model_creation_utils.create_model(cfg_m3, mesh, rngs=nnx.Rngs(7))
  layout = _layout_for(cfg_m3)
  _copy_legacy_unscanned_to_m3(legacy, m3, layout)
  return legacy, m3, cfg_m3, layout


def _random_batch(config, seed: int = 0, batch: int = 2, length: int = 8) -> dict[str, jax.Array]:
  keys = jax.random.split(jax.random.key(seed), 2)
  return {
      "inputs": jax.random.randint(keys[0], (batch, length), 0, config.vocab_size),
      "targets": jax.random.randint(keys[1], (batch, length), 0, config.vocab_size),
      "positions": jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length)),
      "segment_ids": jnp.ones((batch, length), jnp.int32),
  }


def _legacy_routers_in_layer_order(legacy: nnx.Module) -> list[nnx.Module]:
  """Returns legacy `GateLogit` modules sorted by numeric decoder layer index (not alphabetical)."""
  found = []
  for path, node in nnx.iter_graph(legacy):
    if type(node).__name__ == "GateLogit":
      match = _LEGACY_LAYER_RE.fullmatch(str(path[1]))
      assert match is not None, f"Unexpected legacy router path: {path}"
      found.append((int(match.group(1)), node))
  found.sort(key=lambda pair: pair[0])
  return [node for _, node in found]


def _legacy_logits(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  logits = model(
      batch["inputs"],
      batch["positions"],
      decoder_segment_ids=batch["segment_ids"],
      enable_dropout=False,
      model_mode="train",
  )
  nnx.pop(model, nnx.Intermediate)
  return logits


def _m3_logits(model: nnx.Module, batch: dict[str, jax.Array]) -> jax.Array:
  return model(batch["inputs"], batch["positions"], batch["segment_ids"])


def _cross_entropy(logits: jax.Array, batch: dict[str, jax.Array], config) -> jax.Array:
  xent, _ = max_utils.cross_entropy_with_logits(logits, jax.nn.one_hot(batch["targets"], config.vocab_size))
  return jnp.mean(xent)


def _one_device_legacy_mesh(config) -> jax.sharding.Mesh:
  return jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(config.mesh_axes)), config.mesh_axes)


class KimiK3ComparisonTest(absltest.TestCase):
  """Compares legacy Kimi-K3 (`use_m3_model=False`) with m3 Kimi-K3 (`use_m3_model=True`) on identical weights."""

  def setUp(self):
    super().setUp()
    self.mesh = _one_device_legacy_mesh(m3_test_utils.tiny_config(_MODEL))
    self.enter_context(jax.set_mesh(self.mesh))

  def test_create_model_routes_to_m3(self):
    cfg = m3_test_utils.tiny_config(_MODEL)
    model = model_creation_utils.create_model(cfg, self.mesh, rngs=nnx.Rngs(0))
    self.assertIsInstance(model, KimiK3Model)
    logits = nnx.jit(_m3_logits)(model, _random_batch(cfg))
    self.assertEqual(logits.shape, (2, 8, cfg.vocab_size))
    self.assertTrue(bool(jnp.all(jnp.isfinite(logits))))

  def test_parameters_match(self):
    """Exact 1-to-1 bijection of parameter paths, shapes, and dtypes between legacy and m3 Kimi-K3."""
    legacy, m3, cfg, layout = _build_pair(self.mesh)
    flat_legacy = _legacy_params_as_m3(legacy, layout)
    flat_m3 = m3_test_utils.flat_params(m3)
    self.assertEqual(sorted(map(str, flat_legacy)), sorted(map(str, flat_m3)))
    for path, value in flat_m3.items():
      self.assertEqual(value.shape, flat_legacy[path].shape, path)
      self.assertEqual(value.dtype, flat_legacy[path].dtype, path)

    # Spot-check every distinct Kimi-K3 submodule path.
    self.assertIn(("decoder", "layers", "layers", 0, "self_attention", "q_conv1d", "kernel"), flat_m3)
    self.assertIn(("decoder", "layers", "layers", 0, "self_attention", "A_log"), flat_m3)
    self.assertIn(("decoder", "layers", "layers", 0, "mlp", "wi_0", "kernel"), flat_m3)
    self.assertIn(("decoder", "layers", "layers", 3, "self_attention", "g_proj", "kernel"), flat_m3)
    self.assertIn(
        ("decoder", "layers", "layers", 4, "layers_0", "mlp", "routed_experts", "gate", "linear", "kernel"), flat_m3
    )
    self.assertIn(("decoder", "output_attn_res_proj", "kernel"), flat_m3)
    self.assertIn(("decoder", "output_attn_res_norm", "scale"), flat_m3)

    # RouterBias must remain non-Param state, stored in float32 when float32_gate_logits=True.
    self.assertNotIn(("decoder", "layers", "layers", 1, "mlp", "routed_experts", "gate", "bias"), flat_m3)
    biases = nnx.to_flat_state(nnx.state(m3, RouterBias))
    self.assertLen(biases, cfg.num_decoder_layers - cfg.first_num_dense_layers)
    for _, var in biases:
      self.assertEqual(var[...].dtype, jnp.float32)

  def test_forward_logits_match_fp32_unscanned_and_scanned(self):
    """Exact fp32 forward logits parity for multi-chunk unpacked, trailing-padded, biased-router, and scanned models."""
    legacy, m3, cfg, _ = _build_pair(self.mesh, dtype="float32", weight_dtype="float32")
    legacy_fn, m3_fn = nnx.jit(_legacy_logits), nnx.jit(_m3_logits)
    # length=16 exercises 2 KDA chunks (kda_chunk_size=8) and inter-chunk recurrent state!
    batch = _random_batch(cfg, length=16)

    logits_legacy = legacy_fn(legacy, batch)
    logits_m3 = m3_fn(m3, batch)
    diff = float(jnp.max(jnp.abs(logits_legacy - logits_m3)))
    self.assertLess(diff, 1e-4, f"fp32 forward logits max_abs_diff={diff}")

    # Trailing padding mask (segment_ids == 0 on padded suffix): KDA and MLA must both match legacy.
    padded = {
        **batch,
        "segment_ids": jnp.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            ],
            dtype=jnp.int32,
        ),
    }
    valid = (padded["segment_ids"] != 0)[..., None]
    pad_diff = float(jnp.max(jnp.abs(jnp.where(valid, legacy_fn(legacy, padded) - m3_fn(m3, padded), 0.0))))
    self.assertLess(pad_diff, 1e-4, f"fp32 padded forward logits max_abs_diff={pad_diff}")

    # Distinct non-zero per-layer RouterBias changes selection without altering weights; must match legacy.
    legacy_routers = _legacy_routers_in_layer_order(legacy)
    m3_routers = [node for _, node in nnx.iter_graph(m3) if isinstance(node, KimiK3Router)]
    self.assertLen(legacy_routers, cfg.num_decoder_layers - cfg.first_num_dense_layers)
    self.assertLen(m3_routers, len(legacy_routers))
    for i, (lr, mr) in enumerate(zip(legacy_routers, m3_routers)):
      bias = jax.random.normal(jax.random.key(100 + i), (cfg.num_experts,), jnp.float32) * 0.5
      lr.bias[...] = bias.astype(lr.bias[...].dtype)
      mr.bias[...] = bias.astype(mr.bias[...].dtype)

    batch2 = _random_batch(cfg, seed=2, length=16)
    logits_legacy_biased = legacy_fn(legacy, batch2)
    logits_m3_biased = m3_fn(m3, batch2)
    bias_diff = float(jnp.max(jnp.abs(logits_legacy_biased - logits_m3_biased)))
    self.assertLess(bias_diff, 1e-4, f"fp32 biased-router logits max_abs_diff={bias_diff}")

    # Apply m3 scan_layers on the same weights + biases and verify parity against legacy!
    m3_scanned = m3_scan.apply_scan(m3, param_scan_axis=cfg.param_scan_axis)
    logits_m3_scanned = nnx.jit(_m3_logits)(m3_scanned, batch2)
    scan_diff = float(jnp.max(jnp.abs(logits_legacy_biased - logits_m3_scanned)))
    self.assertLess(scan_diff, 1e-4, f"fp32 scanned m3 vs legacy logits max_abs_diff={scan_diff}")

  def test_forward_logits_match_bf16(self):
    """Per-submodule and full 13-layer bfloat16 parity against legacy MaxText Kimi-K3."""
    legacy, m3, cfg, _ = _build_pair(self.mesh, dtype="bfloat16", weight_dtype="bfloat16")
    batch = _random_batch(cfg, seed=3)

    # Submodule-level bf16 checks: KDA, dense MLP, router, shared expert are bit-exact;
    # routed_experts differs by <= 1 bf16 ULP from m3/core/moe.py's float32 combine.
    x = jax.random.normal(jax.random.key(0), (2, 8, cfg.emb_dim), jnp.bfloat16)
    l0, m0 = legacy.decoder.layers_0, m3.decoder.layers.layers[0]
    kda_l, _, _ = l0.self_attention(x, model_mode="train", decoder_segment_ids=batch["segment_ids"])
    kda_m = m0.self_attention(x, decoder_segment_ids=batch["segment_ids"])
    self.assertEqual(float(jnp.max(jnp.abs(kda_l - kda_m))), 0.0)
    self.assertEqual(float(jnp.max(jnp.abs(l0.mlp(x) - m0.mlp(x)))), 0.0)

    l1, m1 = legacy.decoder.layers_1, m3.decoder.layers.layers[1]
    gl, pre_l = l1.mlp.routed_experts.gate(x)
    gm, pre_m = m1.mlp.routed_experts.gate(x)
    self.assertEqual(float(jnp.max(jnp.abs(gl - gm))), 0.0)
    self.assertEqual(float(jnp.max(jnp.abs(pre_l - pre_m))), 0.0)
    self.assertEqual(float(jnp.max(jnp.abs(l1.mlp.shared_expert(x) - m1.mlp.shared_expert(x)))), 0.0)
    xl = l1.mlp.routed_expert_down_proj(x)
    yl, _, _ = l1.mlp.routed_experts(xl, gate_inputs=x)
    ym = m1.mlp.routed_experts(m1.mlp.routed_expert_down_proj(x), gate_inputs=x)
    self.assertLess(float(jnp.max(jnp.abs(yl.astype(jnp.float32) - ym.astype(jnp.float32)))), 5e-3)

    l3, m3_mla = legacy.decoder.layers_3, m3.decoder.layers.layers[3]
    al, _ = l3.self_attention(
        x, x, batch["positions"], decoder_segment_ids=batch["segment_ids"], deterministic=True, model_mode="train"
    )
    am = m3_mla.self_attention(x, decoder_positions=batch["positions"], decoder_segment_ids=batch["segment_ids"])
    self.assertLess(float(jnp.max(jnp.abs(al.astype(jnp.float32) - am.astype(jnp.float32)))), 1e-2)

    # Strong bias spacing (> 1.0, the full sigmoid range) guarantees identical top-k expert
    # selection across 12 random-weight MoE layers so 1-ULP bf16 rounding from `m3/core/moe.py`'s
    # float32 combine does not trigger discrete routing flips.
    strong_bias = jnp.arange(cfg.num_experts, dtype=jnp.float32) * 5.0
    for lr, mr in zip(
        _legacy_routers_in_layer_order(legacy),
        [node for _, node in nnx.iter_graph(m3) if isinstance(node, KimiK3Router)],
    ):
      lr.bias[...] = strong_bias.astype(lr.bias[...].dtype)
      mr.bias[...] = strong_bias.astype(mr.bias[...].dtype)

    logits_legacy = nnx.jit(_legacy_logits)(legacy, batch)
    logits_m3 = nnx.jit(_m3_logits)(m3, batch)
    diff = jnp.abs(logits_legacy - logits_m3)
    max_diff = float(jnp.max(diff))
    mean_diff = float(jnp.mean(diff))
    self.assertLess(mean_diff, 5e-2, f"13L bf16 mean_abs_diff={mean_diff}")
    self.assertLess(max_diff, 0.30, f"13L bf16 max_abs_diff={max_diff}")

  def test_loss_and_gradients_match_fp32(self):
    """Tight fp32 loss and per-parameter gradient parity across all 13 layers."""
    legacy, m3, cfg, layout = _build_pair(self.mesh, dtype="float32", weight_dtype="float32")
    batch = _random_batch(cfg, seed=1)

    @nnx.jit
    def legacy_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_legacy_logits(m, b), b, cfg))(model)

    @nnx.jit
    def m3_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_m3_logits(m, b), b, cfg))(model)

    loss_legacy, grads_legacy = legacy_vg(legacy, batch)
    loss_m3, grads_m3 = m3_vg(m3, batch)
    self.assertLess(abs(float(loss_legacy) - float(loss_m3)), 1e-5)

    flat_legacy = _legacy_params_as_m3(grads_legacy, layout)
    flat_m3 = m3_test_utils.flat_params(grads_m3)
    self.assertEqual(sorted(map(str, flat_legacy)), sorted(map(str, flat_m3)))
    for path in flat_m3:
      g_legacy, g_m3 = flat_legacy[path], flat_m3[path]
      diff = float(jnp.max(jnp.abs(g_legacy - g_m3)))
      scale = float(jnp.max(jnp.abs(g_legacy)))
      self.assertTrue(diff < 1e-4 or diff / (scale + 1e-7) < 1e-3, f"{path}: diff={diff:.4g}, scale={scale:.4g}")

  def test_loss_and_gradients_match_bf16(self):
    """Bfloat16 loss and per-parameter gradient parity across a full hybrid cycle against legacy Kimi-K3."""
    # One complete 4-layer hybrid cycle (dense KDA, 2 MoE KDA, MoE NoPE MLA + AttnRes)
    # isolates bf16 numerical parity without 13-layer deep backward bf16 drift.
    legacy, m3, cfg, layout = _build_pair(
        self.mesh,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        base_num_decoder_layers=4,
        full_attn_layers=[3],
    )
    # Strong bias spacing (> 1.0, the full sigmoid range) keeps top-k routing identical in bf16.
    strong_bias = jnp.arange(cfg.num_experts, dtype=jnp.float32) * 5.0
    for lr, mr in zip(
        _legacy_routers_in_layer_order(legacy),
        [node for _, node in nnx.iter_graph(m3) if isinstance(node, KimiK3Router)],
    ):
      lr.bias[...] = strong_bias.astype(lr.bias[...].dtype)
      mr.bias[...] = strong_bias.astype(mr.bias[...].dtype)
    batch = _random_batch(cfg, seed=5)

    @nnx.jit
    def legacy_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_legacy_logits(m, b), b, cfg))(model)

    @nnx.jit
    def m3_vg(model, b):
      return nnx.value_and_grad(lambda m: _cross_entropy(_m3_logits(m, b), b, cfg))(model)

    loss_legacy, grads_legacy = legacy_vg(legacy, batch)
    loss_m3, grads_m3 = m3_vg(m3, batch)
    self.assertLess(abs(float(loss_legacy) - float(loss_m3)) / (abs(float(loss_legacy)) + 1e-6), 1e-3)

    flat_legacy = _legacy_params_as_m3(grads_legacy, layout)
    flat_m3 = m3_test_utils.flat_params(grads_m3)
    self.assertEqual(sorted(map(str, flat_legacy)), sorted(map(str, flat_m3)))
    for path in flat_m3:
      g_legacy = np.asarray(flat_legacy[path].astype(jnp.float32))
      g_m3 = np.asarray(flat_m3[path].astype(jnp.float32))
      diff = float(np.max(np.abs(g_legacy - g_m3)))
      scale = float(np.max(np.abs(g_legacy)))
      norm_l = float(np.linalg.norm(g_legacy))
      norm_m = float(np.linalg.norm(g_m3))
      if norm_l > 0.0:
        cos = float(np.dot(g_legacy.ravel(), g_m3.ravel()) / (norm_l * norm_m + 1e-12))
        self.assertGreater(cos, 0.99, f"{path}: cos={cos:.6f}, diff={diff:.4g}, scale={scale:.4g}")
      self.assertTrue(diff < 0.08 or diff / (scale + 1e-6) < 0.20, f"{path}: diff={diff:.4g}, scale={scale:.4g}")

  def test_perturbations_visibly_affect_logits(self):
    """Negative controls: perturbing key Kimi-K3 components must visibly change model logits."""
    cfg = m3_test_utils.tiny_config(_MODEL, dtype="float32", weight_dtype="float32")
    model = model_creation_utils.create_model(cfg, self.mesh, rngs=nnx.Rngs(11))
    batch = _random_batch(cfg, seed=4)
    base = np.asarray(nnx.jit(_m3_logits)(model, batch))

    targets = [
        ("attn_res_proj", model.decoder.layers.layers[1].self_attention_res_proj.kernel),
        ("output_attn_res_proj", model.decoder.output_attn_res_proj.kernel),
        ("kda_A_log", model.decoder.layers.layers[0].self_attention.A_log),
        ("mla_g_proj", model.decoder.layers.layers[3].self_attention.g_proj.kernel),
        ("routed_expert_norm", model.decoder.layers.layers[1].mlp.routed_expert_norm.scale),
        ("router_bias", model.decoder.layers.layers[1].mlp.routed_experts.gate.bias),
    ]
    for name, var in targets:
      orig = var[...]
      var[...] = orig + jnp.asarray(0.5, dtype=orig.dtype)
      if name == "router_bias":
        # Non-uniform perturbation so top-k expert selection actually changes.
        var[...] = orig + jnp.arange(orig.shape[0], dtype=orig.dtype)
      perturbed = np.asarray(nnx.jit(_m3_logits)(model, batch))
      var[...] = orig
      self.assertGreater(float(np.max(np.abs(perturbed - base))), 1e-4, f"Perturbing {name} had no effect.")


class KimiK3M3Test(parameterized.TestCase):
  """m3-native Kimi-K3 tests: scan/remat, sharding, multi-device EP, loop, FLOPs, and config refusals."""

  def test_scan_remat_equivalence_and_unscan(self):
    """All 4 `(scan, remat)` modes match identically on logits & grads, and `unscan` round-trips."""
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL, dtype="float32", weight_dtype="float32")
      base = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      routers = [node for _, node in nnx.iter_graph(base) if isinstance(node, KimiK3Router)]
      for i, router in enumerate(routers):
        router.bias[...] = jax.random.normal(jax.random.key(20 + i), (cfg.num_experts,), jnp.float32)
      batch = _random_batch(cfg)
      expected_logits = np.asarray(nnx.jit(_m3_logits)(base, batch))
      expected_loss, expected_grads = nnx.jit(
          nnx.value_and_grad(lambda mod: _cross_entropy(_m3_logits(mod, batch), batch, cfg))
      )(base)
      expected_bias = {p: np.asarray(v[...]) for p, v in nnx.to_flat_state(nnx.state(base, RouterBias))}
      base_state = nnx.state(base)

      for do_scan, remat_policy in ((False, "full"), (True, "none"), (True, "full")):
        with self.subTest(scan=do_scan, remat=remat_policy):
          model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
          nnx.update(model, jax.tree.map(lambda x: x, base_state))
          if do_scan:
            model = m3_scan.apply_scan(model, param_scan_axis=cfg.param_scan_axis)
            # Prefix runs: [0 (dense KDA)], [1,2 (MoE KDA)], [3 (MoE MLA)], 2 cycle blocks, [12 (MoE MLA)].
            runs = list(model.decoder.layers)
            self.assertEqual([run.num_layers for run in runs], [1, 2, 1, 2, 1])
            self.assertTrue(isinstance(runs[3], KimiK3CycleBlock))
          if remat_policy != "none":
            model = m3_remat.apply_remat(model, m3_remat.Remat(policy=m3_remat.remat_policy(remat_policy)))

          logits = np.asarray(nnx.jit(_m3_logits)(model, batch))
          np.testing.assert_allclose(logits, expected_logits, rtol=1e-5, atol=1e-5)
          loss, grads = nnx.jit(nnx.value_and_grad(lambda mod: _cross_entropy(_m3_logits(mod, batch), batch, cfg)))(model)
          np.testing.assert_allclose(float(loss), float(expected_loss), rtol=1e-5, atol=1e-5)
          # Check non-Param RouterBias state was not mutated by forward/backward.
          if not do_scan:
            actual_bias = {p: np.asarray(v[...]) for p, v in nnx.to_flat_state(nnx.state(model, RouterBias))}
            for p, arr in expected_bias.items():
              np.testing.assert_array_equal(actual_bias[p], arr)
          else:
            # Unscan recovers the unscanned model structure and matches logits.
            unscanned_target = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(99))
            recovered = m3_scan.unscan(model, unscanned_target)
            np.testing.assert_allclose(
                np.asarray(nnx.jit(_m3_logits)(recovered, batch)), expected_logits, rtol=1e-5, atol=1e-5
            )
            # Unscan grads too and verify every gradient leaf matches unscanned!
            grad_model = nnx.merge(nnx.graphdef(model), nnx.state(grads), nnx.state(model, RouterBias))
            recovered_grads = m3_scan.unscan(grad_model, m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(100)))
            flat_exp = m3_test_utils.flat_params(expected_grads)
            flat_got = m3_test_utils.flat_params(recovered_grads)
            for p in flat_exp:
              np.testing.assert_allclose(flat_got[p], flat_exp[p], rtol=1e-3, atol=1e-3, err_msg=str(p))

  def test_every_parameter_gets_finite_nonzero_gradient(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    # Layer 0 has 0 committed AttnRes blocks before self-attention, so softmax over the lone
    # prefix_sum slot is identically 1.0 (zero derivative on layer 0's pre-attention AttnRes weights).
    structurally_zero_paths = {
        ("decoder", "layers", "layers", 0, "self_attention_res_norm", "scale"),
        ("decoder", "layers", "layers", 0, "self_attention_res_proj", "kernel"),
    }
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL)
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      batch = _random_batch(cfg)
      grads = nnx.grad(lambda m: _cross_entropy(_m3_logits(m, batch), batch, cfg))(model)
    for path, grad in m3_test_utils.flat_params(grads).items():
      g = np.asarray(grad.astype(jnp.float32))
      self.assertTrue(np.all(np.isfinite(g)), f"Non-finite grad at {path}")
      if path in structurally_zero_paths:
        self.assertEqual(float(np.max(np.abs(g))), 0.0, f"Expected structurally zero grad at {path}")
      else:
        self.assertGreater(float(np.max(np.abs(g))), 0.0, f"Zero grad at {path}")

  def test_weights_shard_over_fsdp(self):
    if jax.device_count() < 2:
      self.skipTest(f"needs >= 2 devices, found {jax.device_count()}")
    cfg = m3_test_utils.tiny_config(_MODEL)
    mesh = create_mesh(ici={"fsdp": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    for path, var in nnx.to_flat_state(nnx.state(model, nnx.Param)):
      spec = var.get_metadata().get("out_sharding")
      self.assertIsNotNone(spec, path)
      self.assertEqual(var[...].sharding.spec, spec, path)
      self.assertFalse(var.get_metadata().get("eager_sharding"), path)
      value = var[...]
      held = math.prod(value.sharding.shard_shape(value.shape)) / value.size
      # KDA conv kernels (4, 1, H*D) and f_b_proj (D, H*D) shard on TP (`heads`), not FSDP, matching legacy.
      is_heads_only = any(seg in ("f_b_proj", "q_conv1d", "k_conv1d", "v_conv1d") for seg in path)
      expected_held = 1.0 if (value.ndim == 1 or is_heads_only) else 0.5
      self.assertEqual(held, expected_held, path)

  def test_weights_shard_over_tp(self):
    if jax.device_count() < 2:
      self.skipTest(f"needs >= 2 devices, found {jax.device_count()}")
    cfg = m3_test_utils.tiny_config(_MODEL, use_tokamax_gmm=True, use_gmm_v2=True)
    mesh = create_mesh(ici={"tensor": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    params = m3_test_utils.flat_params(model)
    # Head-sharded KDA & MLA weights, MLP weights, and routed expert MLP dim split 2-way on TP.
    for path in (
        ("decoder", "layers", "layers", 0, "self_attention", "q_proj", "kernel"),
        ("decoder", "layers", "layers", 0, "self_attention", "q_conv1d", "kernel"),
        ("decoder", "layers", "layers", 0, "self_attention", "f_b_proj", "kernel"),
        ("decoder", "layers", "layers", 0, "self_attention", "A_log"),
        ("decoder", "layers", "layers", 3, "self_attention", "wq_b", "kernel"),
        ("decoder", "layers", "layers", 3, "self_attention", "g_proj", "kernel"),
        ("decoder", "layers", "layers", 1, "mlp", "routed_experts", "wi_0"),
        ("decoder", "layers", "layers", 1, "mlp", "shared_expert", "wi_0", "kernel"),
        ("decoder", "logits_dense", "kernel"),
    ):
      v = params[path]
      self.assertEqual(math.prod(v.sharding.shard_shape(v.shape)) / v.size, 0.5, path)
    # Latent down/up projections and router gate stay replicated under TP alone.
    for path in (
        ("decoder", "layers", "layers", 1, "mlp", "routed_expert_down_proj", "kernel"),
        ("decoder", "layers", "layers", 1, "mlp", "routed_expert_up_proj", "kernel"),
        ("decoder", "layers", "layers", 1, "mlp", "routed_experts", "gate", "linear", "kernel"),
        ("decoder", "layers", "layers", 3, "self_attention", "wq_a", "kernel"),
    ):
      v = params[path]
      self.assertEqual(math.prod(v.sharding.shard_shape(v.shape)) / v.size, 1.0, path)

  def test_expert_parallel_parity_and_no_expert_all_gather(self):
    """EP=2 with `gmm_v2` matches 1-device logits & grads and emits zero expert-weight `all-gather`."""
    if jax.device_count() < 2:
      self.skipTest(f"needs >= 2 devices, found {jax.device_count()}")
    cfg_1d = m3_test_utils.tiny_config(
        _MODEL,
        dtype="float32",
        weight_dtype="float32",
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        per_device_batch_size=2,
    )
    cfg_ep = m3_test_utils.tiny_config(
        _MODEL,
        dtype="float32",
        weight_dtype="float32",
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        ici_expert_parallelism=2,
        per_device_batch_size=1,
    )
    mesh_1d = create_mesh(devices=jax.devices()[:1])
    mesh_ep = create_mesh(ici={"expert": 2}, devices=jax.devices()[:2])
    batch = _random_batch(cfg_1d, seed=9, batch=2, length=16)

    with jax.set_mesh(mesh_1d):
      m_1d = m3_models.create_model(cfg_1d, mesh_1d, rngs=nnx.Rngs(3))
      logits_1d = np.asarray(nnx.jit(_m3_logits)(m_1d, batch))
      loss_1d, grads_1d = nnx.jit(nnx.value_and_grad(lambda mod: _cross_entropy(_m3_logits(mod, batch), batch, cfg_1d)))(
          m_1d
      )
      ref_params = {p: np.asarray(v[...]) for p, v in nnx.to_flat_state(nnx.state(m_1d, nnx.Param))}

    with jax.set_mesh(mesh_ep):
      m_ep = m3_models.create_model(cfg_ep, mesh_ep, rngs=nnx.Rngs(99))
      # Copy exact weights onto EP mesh respecting each parameter's sharding.
      ep_flat = nnx.to_flat_state(nnx.state(m_ep, nnx.Param))
      updated = [(p, jax.device_put(jnp.asarray(ref_params[p]), var[...].sharding)) for p, var in ep_flat]
      nnx.update(m_ep, nnx.from_flat_state(updated))

      # Expert weights must be split 2-way on axis 0.
      wi_0 = m_ep.decoder.layers.layers[1].mlp.routed_experts.wi_0[...]
      self.assertEqual(wi_0.sharding.shard_shape(wi_0.shape)[0] * 2, wi_0.shape[0])

      @nnx.jit
      def ep_forward(m, b):
        return _m3_logits(m, b)

      lowered = ep_forward.lower(m_ep, batch)
      hlo_text = lowered.compile().as_text()
      # Ensure no all-gather materializes full (E=8, 32, 24) or (E=8, 24, 32) expert weights.
      for line in hlo_text.splitlines():
        if _ALL_GATHER_OP_RE.search(line):
          self.assertNotRegex(line, r"f32\[8,(?:32,24|24,32)\]", f"Expert weight all-gather found: {line}")

      logits_ep = np.asarray(ep_forward(m_ep, batch))
      np.testing.assert_allclose(logits_ep, logits_1d, rtol=1e-4, atol=1e-4)

      loss_ep, grads_ep = nnx.jit(nnx.value_and_grad(lambda mod: _cross_entropy(_m3_logits(mod, batch), batch, cfg_ep)))(
          m_ep
      )
      np.testing.assert_allclose(float(loss_ep), float(loss_1d), rtol=1e-4, atol=1e-4)
      flat_g1 = m3_test_utils.flat_params(grads_1d)
      flat_gep = m3_test_utils.flat_params(grads_ep)
      for p in flat_g1:
        np.testing.assert_allclose(np.asarray(flat_gep[p]), np.asarray(flat_g1[p]), rtol=1e-3, atol=1e-3, err_msg=str(p))

  def test_m3_train_loop_and_flops(self):
    """End-to-end `m3/train/loop.py` execution (unscanned & scanned) and FLOPs accounting."""
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        cfg = m3_test_utils.tiny_config(
            _MODEL,
            scan_layers=scan_layers,
            steps=2,
            max_target_length=16,
            per_device_batch_size=1,
            dtype="float32",
            weight_dtype="float32",
            ici_fsdp_parallelism=-1,
            ici_data_parallelism=1,
        )
        loss = loop.train_loop(cfg)
        self.assertTrue(math.isfinite(loss), loss)

    full_cfg = m3_test_utils.tiny_config(_MODEL, per_device_batch_size=2, max_target_length=64)
    total, weight, attn = m3_models.calculate_tflops_per_device(full_cfg, log=False)
    self.assertGreater(total, 0.0)
    self.assertAlmostEqual(total, weight + attn, places=6)

  def test_vocab_tiling_head_and_edge_variants(self):
    """Output head handles 2D vocab tiles, and `q_lora_rank=0` / `shared_experts=0` run cleanly."""
    mesh = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh):
      cfg = m3_test_utils.tiny_config(_MODEL)
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      hidden_2d = jnp.ones((4, cfg.emb_dim), cfg.dtype)
      tiled_logits = model.logits_from_hidden_states_for_vocab_tiling(hidden_2d, deterministic=True)
      self.assertEqual(tiled_logits.shape, (4, cfg.vocab_size))
      self.assertEqual(tiled_logits.dtype, jnp.float32)

      cfg_edge = m3_test_utils.tiny_config(
          _MODEL,
          q_lora_rank=0,
          shared_experts=0,
          num_shared_experts=0,
          shared_intermediate_size=0,
          base_num_decoder_layers=4,
          full_attn_layers=[3],
      )
      edge_model = m3_models.create_model(cfg_edge, mesh, rngs=nnx.Rngs(1))
      self.assertLen(edge_model.decoder.layers.layers, 4)
      self.assertTrue(all(isinstance(l, KimiK3DecoderLayer) for l in edge_model.decoder.layers.layers))
      self.assertIsNone(edge_model.decoder.layers.layers[1].mlp.shared_expert)
      logits = nnx.jit(_m3_logits)(edge_model, _random_batch(cfg_edge))
      self.assertTrue(bool(jnp.all(jnp.isfinite(logits))))

  @parameterized.named_parameters(
      ("load_balance_loss", {"load_balance_loss_weight": 0.01}, "load_balance_loss_weight"),
      ("tied_embeddings", {"logits_via_embedding": True}, "logits_via_embedding"),
      (
          "ring_of_experts",
          {"ici_expert_parallelism": 2, "use_ring_of_experts": True, "use_tokamax_gmm": True, "use_gmm_v2": True},
          "use_ring_of_experts",
      ),
  )
  def test_refuses_unsupported_settings(self, overrides, pattern):
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_config(_MODEL, **overrides)
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex((ValueError, NotImplementedError), pattern):
        model_creation_utils.create_model(cfg, mesh, rngs=nnx.Rngs(0))

  def test_refuses_explicit_sharding_mesh(self):
    cfg = m3_test_utils.tiny_config(_MODEL)
    explicit_mesh = create_mesh(devices=jax.devices()[:1], explicit=True)
    with self.assertRaisesRegex(ValueError, "explicit"):
      m3_models.create_model(cfg, explicit_mesh, rngs=nnx.Rngs(0))

  def test_quantization_skip_submodules_and_fp8_full(self):
    """Non-matmul convs, AttnRes scalar projections, and 3D routed experts skip dense Qwix cleanly."""
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_config(
        _MODEL, quantization="fp8_full", use_qwix_quantization=True, quantize_router_proj=False
    )
    with jax.set_mesh(mesh):
      model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
      model = m3_scan.apply_scan(model, param_scan_axis=cfg.param_scan_axis)
      plan = m3_quant.plan(model, quantize_routers=False)
      self.assertEmpty(plan.uncovered)
      self.assertNotEmpty(plan.quantized)
      self.assertNotEmpty(plan.skipped)
      toks = jax.ShapeDtypeStruct((1, 8), jnp.int32)
      pos = jax.ShapeDtypeStruct((1, 8), jnp.int32)
      quantized = m3_quant.maybe_quantize(model, cfg, toks, pos)
      self.assertGreater(m3_quant.quantized_matmuls(quantized, jnp.float8_e4m3fn, toks, pos), 0)


if __name__ == "__main__":
  absltest.main()
