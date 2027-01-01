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

"""CPU parity tests of the fused 3D-layout expert path (moe_use_fused_gmm3d).

On CPU the fused path runs its pure-JAX reference emulation of the Lineage
gmmv2 kernels (same quantization points, dense XLA ops), so these tests check
the integration: routing / index conventions, the fused gate parameter, the
SwiGLU + routing-coefficient placement, the top-k combine and every gradient
(tokens, fused gate weight, linear weight, router weights) against the unfused
megablox / ragged_dot path of RoutedMoE, unquantized (tight) and in fp8 (within
quantization noise).

The reference emulation does not read the kernel-only options (prequant_dy,
early_dwo_rs, sc_routed_gather, exact_topk_*, inv_perm_combine,
relayout_x_2d_to_3d, fused_quant_relayout, wgrad_schedule_mode), so no test
here compares module runs that differ only in them. On CPU the new Pallas
kernels are checked in interpret mode, and the kernel path is only lowered
ahead of time for TPU7x. Kernel-versus-reference numerics and the bit-identity
of the schedule modes are checked on TPU in tests/moe_fused_gmm3d_tpu_test.py.

Run with 4 CPU devices: XLA_FLAGS=--xla_force_host_platform_device_count=4.
"""


import dataclasses
import functools
import importlib.util
import unittest

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import DecoderBlockType
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.ragged import ragged_sort_tc
from maxtext.layers import fsdp_prefetch
from maxtext.layers import moe
from maxtext.layers import moe_fused_gmm3d
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import qwix


_E, _K, _D, _F = 8, 2, 256, 128


def _rel_err(a, b):
  a = np.asarray(a, np.float32)
  b = np.asarray(b, np.float32)
  denom = np.linalg.norm(b)
  return float(np.linalg.norm(a - b) / denom) if denom > 0 else float(np.max(np.abs(a - b)))


def _max_abs(a, b):
  return float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))


def _random_routing(key, num_tokens, num_experts, top_k):
  """Returns (weights [N, k] f32, sort_indices [N*k] int32, group_sizes [E] int32)."""
  logits = jax.random.normal(key, (num_tokens, num_experts), jnp.float32)
  top_w, top_i = jax.lax.top_k(logits, top_k)
  weights = jax.nn.softmax(top_w, axis=-1)
  flat = top_i.reshape(-1)
  sort_indices = jnp.argsort(flat).astype(jnp.int32)
  group_sizes = jnp.bincount(flat, length=num_experts).astype(jnp.int32)
  return weights, sort_indices, group_sizes, top_i


def _make_config(fused, dtype, quantized, **overrides):
  """Builds a small Qwen3-MoE config; `fused` selects `moe_use_fused_gmm3d`, `quantized` adds fp8 Qwix."""
  kwargs = {
      "run_name": "moe_fused_gmm3d_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
      "decoder_block": "qwen3_moe",
      "base_emb_dim": _D,
      "base_mlp_dim": _F,
      "base_moe_mlp_dim": _F,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2,
      "head_dim": 64,
      "num_experts": _E,
      "num_experts_per_tok": _K,
      "norm_topk_prob": True,
      "mlp_activations": ["silu", "linear"],
      "max_target_length": 64,
      "per_device_batch_size": 1,
      "ici_fsdp_parallelism": 4,
      "dtype": dtype,
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "sparse_matmul": True,
      "megablox": True,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_custom_sort_vjp": True,
      "moe_flat_fsdp_weights": True,
      "moe_use_direct_token_gather": True,
      "moe_use_fused_gmm3d": fused,
      "load_balance_loss_weight": 0.0,
      "float32_gate_logits": True,
      "capacity_factor": -1.0,
  }
  if quantized:
    kwargs.update(
        quantization="fp8_full",
        use_qwix_quantization=True,
        quantize_router_proj=False,
        weight_quantization_calibration_method="fixed,-224,224",
        act_quantization_calibration_method="fixed,-224,224",
        bwd_quantization_calibration_method="absmax",
        shard_embed_moe_on_fsdp=True,
    )
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _fp8_rule(cfg):
  return [
      qwix.QtRule(
          module_path=".*",
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e5m2,
          weight_calibration_method=cfg.weight_quantization_calibration_method,
          act_calibration_method=cfg.act_quantization_calibration_method,
          bwd_calibration_method=cfg.bwd_quantization_calibration_method,
          op_names=("gmm", "ragged_dot"),
      )
  ]


def _state_dict(state):
  """Flattens an nnx State / grad pytree into {key path: array}."""
  out = {}
  for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
    out[jax.tree_util.keystr(path)] = leaf
  return out


def _checkpoint_names(jaxpr) -> list[tuple[str, tuple[int, ...]]]:
  """(name, shape) of every `checkpoint_name` in `jaxpr`, recursively."""
  named = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "name":
      named.append((eqn.params["name"], eqn.outvars[0].aval.shape))
    for param in eqn.params.values():
      for sub in param if isinstance(param, (tuple, list)) else (param,):
        if hasattr(sub, "eqns"):
          named.extend(_checkpoint_names(sub))
        elif hasattr(sub, "jaxpr") and hasattr(sub.jaxpr, "eqns"):
          named.extend(_checkpoint_names(sub.jaxpr))
  return named


class _ConfigWithOverrides:
  """Reads attributes from `base` except the overridden ones."""

  def __init__(self, base, **overrides):
    self.__dict__.update(_base=base, _overrides=overrides)

  def __getattr__(self, name):
    overrides = self.__dict__["_overrides"]
    return overrides[name] if name in overrides else getattr(self.__dict__["_base"], name)


def _find(d, *names):
  for key, val in d.items():
    if all(f"'{n}'" in key or f".{n}" in key or f"/{n}" in key for n in names):
      return val
  raise KeyError(f"{names} not in {list(d)}")


# The Lineage kernels (`maxtext.experimental.lineage`) import typeguard, which the GitHub CPU and TPU test images
# don't install; the tests that load them still run where typeguard is installed.
_requires_lineage_kernels = unittest.skipUnless(
    importlib.util.find_spec("typeguard") is not None, "The Lineage kernels need typeguard."
)


class FusedGmm3dRoutedMoeTest(parameterized.TestCase):
  """RoutedMoE with moe_use_fused_gmm3d=True (CPU reference) vs the unfused sparse_matmul path.

  The unfused reference uses 3D [E, rows, cols] weights (the CPU jax.lax.ragged_dot fallback of the unfused
  path does not take the flat FSDP layout); the fused model uses the flat fused parameter, and in the fp8 case
  the (expert, fsdp) row sharding with the in-shard_map quantize + all-gather / reduce-scatter of the weights.
  """

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("needs 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")

  def _build(self, cfg, mesh, quantized):
    """Builds a `RoutedMoE` for `cfg`, optionally Qwix-quantized to fp8."""
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
      if quantized:
        dummy = jnp.zeros((int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, _D), cfg.dtype)
        model = qwix.quantize_model(model, qwix.QtProvider(_fp8_rule(cfg)), dummy)
    return model

  def _run(self, cfg, mesh, model, x, cot):
    """Returns `(y, param_grads, x_grad)` of the `sum(y * cot)` loss for `model`."""
    nnx.pop(model, nnx.Intermediate)
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss(params_, x_):
      m = nnx.merge(graphdef, params_, rest)
      y, _, _ = m(x_)
      return jnp.sum(y.astype(jnp.float32) * cot), y

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      (_, y), (gparams, gx) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(params, x)
    return np.asarray(y, np.float32), _state_dict(gparams), np.asarray(gx, np.float32)

  def _compare(self, dtype, fused_quantized, tol_y, tol_grad, tag):
    """Checks the fused path against the unfused reference on outputs and gradients."""
    # Reference: unfused, unquantized, 3D weights. Fused: flat fused param (+ fp8 QAG when quantized).
    cfg_ref = _make_config(False, "float32" if fused_quantized else dtype, False, moe_flat_fsdp_weights=False)
    cfg_fused = _make_config(True, dtype, fused_quantized)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)
    ref = self._build(cfg_ref, mesh, False)
    fused = self._build(cfg_fused, mesh, fused_quantized)
    # Same weights: wi = concat(wi_0, wi_1) along the output dim ([E, D, F] x 2 -> flat [E * D, 2F]).
    wi_0 = np.asarray(ref.wi_0.value, np.float32).reshape(_E, _D, _F)
    wi_1 = np.asarray(ref.wi_1.value, np.float32).reshape(_E, _D, _F)
    fused.wi.value = jnp.asarray(np.concatenate([wi_0, wi_1], axis=-1).reshape(_E * _D, 2 * _F), fused.wi.value.dtype)
    fused.wo.value = jnp.asarray(np.asarray(ref.wo.value, np.float32).reshape(_E * _F, _D), fused.wo.value.dtype)
    fused.gate.kernel.value = jnp.asarray(ref.gate.kernel.value)

    batch = int(cfg_ref.per_device_batch_size) * jax.device_count()
    key_x, key_c = jax.random.split(jax.random.PRNGKey(1))
    x = jax.random.normal(key_x, (batch, cfg_ref.max_target_length, _D), jnp.float32)
    cot = jax.random.normal(key_c, x.shape, jnp.float32)

    y_ref, g_ref, gx_ref = self._run(cfg_ref, mesh, ref, x.astype(cfg_ref.dtype), cot)
    y_fused, g_fused, gx_fused = self._run(cfg_fused, mesh, fused, x.astype(cfg_fused.dtype), cot)

    dwi_ref = np.concatenate(
        [
            np.asarray(_find(g_ref, "wi_0"), np.float32).reshape(_E, _D, _F),
            np.asarray(_find(g_ref, "wi_1"), np.float32).reshape(_E, _D, _F),
        ],
        axis=-1,
    ).reshape(_E * _D, 2 * _F)
    dwo_ref = np.asarray(_find(g_ref, "wo"), np.float32).reshape(_E * _F, _D)
    comparisons = (
        ("y", y_fused, y_ref, tol_y),
        ("dx", gx_fused, gx_ref, tol_grad),
        ("dwi", np.asarray(_find(g_fused, "wi"), np.float32).reshape(_E * _D, 2 * _F), dwi_ref, tol_grad),
        ("dwo", np.asarray(_find(g_fused, "wo"), np.float32).reshape(_E * _F, _D), dwo_ref, tol_grad),
        (
            "dgate",
            np.asarray(_find(g_fused, "gate", "kernel"), np.float32),
            np.asarray(_find(g_ref, "gate", "kernel"), np.float32),
            tol_grad,
        ),
    )
    failures = []
    for name, a, b, tol in comparisons:
      rel, mx = _rel_err(a, b), _max_abs(a, b)
      print(f"[{tag}] {name}: shape={np.shape(a)} rel_l2={rel:.3e} max_abs={mx:.3e} (tol {tol})")
      if not np.isfinite(a).all() or not rel < tol:
        failures.append(f"{name}: rel_l2={rel:.3e} max_abs={mx:.3e} tol={tol}")
    self.assertFalse(failures, "\n".join(failures))

  def test_fused_param_shape(self):
    cfg = _make_config(True, "float32", False)
    cfg_unfused = _make_config(False, "float32", False)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = self._build(cfg, mesh, False)
    unfused = self._build(cfg_unfused, mesh, False)
    self.assertIsNone(model.wi_0)
    self.assertEqual(tuple(model.wi.value.shape), (_E * _D, 2 * _F))
    self.assertEqual(tuple(model.wo.value.shape), (_E * _F, _D))
    expected_wi = jnp.concatenate(
        [unfused.wi_0.value.reshape(_E, _D, _F), unfused.wi_1.value.reshape(_E, _D, _F)], axis=-1
    ).reshape(_E * _D, 2 * _F)
    np.testing.assert_array_equal(np.asarray(model.wi.value), np.asarray(expected_wi))
    np.testing.assert_array_equal(np.asarray(model.wo.value), np.asarray(unfused.wo.value))
    np.testing.assert_array_equal(np.asarray(model.gate.kernel.value), np.asarray(unfused.gate.kernel.value))

  def test_f32_unquantized_parity(self):
    self._compare("float32", False, tol_y=1e-4, tol_grad=1e-4, tag="module f32")

  def test_fp8_parity_within_quantization_noise(self):
    # Fused fp8 (flat (expert, fsdp)-sharded weights, in-shard_map QAG) vs the unquantized f32 reference.
    self._compare("bfloat16", True, tol_y=0.15, tol_grad=0.2, tag="module fp8 vs f32")

  def test_optimize_remat_nothing_saveable_exact_parity(self):
    """`fused_moe_experts` (`optimize_remat=True`) under `nothing_saveable` matches uncheckpointed VJP bit-exactly."""
    k0, k1, k2, k3, kc = jax.random.split(jax.random.PRNGKey(42), 5)
    num_tokens = 256
    dtype = jnp.bfloat16
    x = jax.random.normal(k0, (num_tokens, _D), dtype)
    wi = (0.05 * jax.random.normal(k1, (_E * _D, 2 * _F), jnp.float32)).astype(dtype)
    wo = (0.05 * jax.random.normal(k2, (_E * _F, _D), jnp.float32)).astype(dtype)
    weights, sort_indices, group_sizes, _ = _random_routing(k3, num_tokens, _E, _K)
    cot = jax.random.normal(kc, (num_tokens, _D), jnp.float32)
    params = moe_fused_gmm3d.FusedGmm3dParams(
        num_experts=_E,
        top_k=_K,
        emb_dim=_D,
        mlp_dim=_F,
        act_qtype=jnp.float8_e4m3fn,
        weight_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        act_scale=224.0 / 448.0,
        weight_scale=224.0 / 448.0,
        compute_dtype=dtype,
        grad_dtype=dtype,
        use_reference=True,
    )

    def body(x_, wi_, wo_, weights_):
      sorted_coeffs = weights_.reshape(-1, 1)[sort_indices]
      return moe_fused_gmm3d.fused_moe_experts(params, x_, wi_, wo_, sorted_coeffs, sort_indices, group_sizes)

    remat_body = jax.checkpoint(body, policy=jax.checkpoint_policies.nothing_saveable)

    def loss_plain(x_, wi_, wo_, weights_):
      y = body(x_, wi_, wo_, weights_)
      return jnp.sum(y.astype(jnp.float32) * cot), y

    def loss_remat(x_, wi_, wo_, weights_):
      y = remat_body(x_, wi_, wo_, weights_)  # pylint: disable=too-many-function-args
      return jnp.sum(y.astype(jnp.float32) * cot), y

    (_, y_p), g_p = jax.jit(jax.value_and_grad(loss_plain, argnums=(0, 1, 2, 3), has_aux=True))(x, wi, wo, weights)
    (_, y_r), g_r = jax.jit(jax.value_and_grad(loss_remat, argnums=(0, 1, 2, 3), has_aux=True))(x, wi, wo, weights)
    np.testing.assert_array_equal(np.asarray(y_r), np.asarray(y_p))
    for idx, name in enumerate(("dx", "dwi", "dwo", "dweights")):
      np.testing.assert_array_equal(np.asarray(g_r[idx]), np.asarray(g_p[idx]), err_msg=name)

  @_requires_lineage_kernels
  def test_ragged_gather_tc_4buf_pipeline_interpret(self):
    """Verifies 4-buffer + 3-slot SMEM ring `ragged_gather_tc` bit-exactness across step counts & tail blocks."""
    from maxtext.experimental.lineage import ops as lineage_ops  # pylint: disable=import-outside-toplevel

    kx, ki = jax.random.split(jax.random.PRNGKey(123))
    x = jax.random.normal(kx, (96, 8, 128), jnp.bfloat16)
    indices = jax.random.randint(ki, (320,), 0, x.shape[0], dtype=jnp.int32)

    # Exercise 1..5 grid steps, partial tail blocks (rem > 0), non-zero start, and with_absmax.
    for max_out in (16, 90):
      for start, n in ((0, 7), (0, 16), (5, 32), (13, 45), (130, 64), (17, min(75, max_out))):
        if n > max_out:
          continue
        out = lineage_ops.ragged_gather_tc(
            x, indices, jnp.int32(start), jnp.int32(n), max_out_tokens=max_out, block_size=16, interpret=True
        )
        ref = x[indices[start : start + n]]
        np.testing.assert_array_equal(
            np.asarray(out[:n], np.float32),
            np.asarray(ref, np.float32),
            err_msg=f"max_out={max_out} start={start} n={n}",
        )
        out_a, amax = lineage_ops.ragged_gather_tc(
            x,
            indices,
            jnp.int32(start),
            jnp.int32(n),
            max_out_tokens=max_out,
            block_size=16,
            with_absmax=True,
            interpret=True,
        )
        np.testing.assert_array_equal(np.asarray(out_a[:n], np.float32), np.asarray(ref, np.float32))
        ref_amax = float(np.max(np.abs(np.asarray(ref, np.float32))))
        self.assertAlmostEqual(float(np.asarray(amax)[0, 0]), ref_amax, places=5)

    # Traced zero valid tokens with `with_absmax=True` (dynamic grid clamped to 1).
    _, amax_zero = lineage_ops.ragged_gather_tc(
        x, indices, jnp.int32(10), jnp.int32(0), max_out_tokens=32, block_size=16, with_absmax=True, interpret=True
    )
    self.assertEqual(float(np.asarray(amax_zero)[0, 0]), 0.0)

  def test_params_validate_rejects_bad_configs(self):
    """`FusedGmm3dParams.validate` accepts the Qwen3-235B kernel tiles and rejects unsupported shapes / options."""
    base_kw = {
        "num_experts": 4,
        "top_k": 2,
        "emb_dim": 4096,
        "mlp_dim": 1536,
        "act_qtype": jnp.float8_e4m3fn,
        "weight_qtype": jnp.float8_e4m3fn,
        "bwd_qtype": jnp.float8_e5m2,
        "act_scale": 1.0,
        "weight_scale": 1.0,
        "dx_tile_m": 512,
        "dx_tile_k": 3072,
        "dx_tile_n": 2048,
    }
    moe_fused_gmm3d.FusedGmm3dParams(**base_kw).validate()
    for bad_overrides in (
        {"emb_dim": 100},
        {"act_qtype": None},
        {"weight_qtype": None},
        {"gate_tile_k": 512},
        {"mlp_dim": 384},
        {"dgrad_tile_n": 100},
        {"dgrad_tile_k": 100},
        {"dx_tile_n": 512},
        {"wgrad_schedule_mode": 99},
    ):
      with self.assertRaises(ValueError):
        moe_fused_gmm3d.FusedGmm3dParams(**{**base_kw, **bad_overrides}).validate()

  def test_top_k_dense_vjp_bit_exact(self):
    """Verifies `top_k_dense_vjp` matches `jax.lax.top_k` bit-exactly (values, indices and gradient)."""
    kx, kg = jax.random.split(jax.random.PRNGKey(2026))

    @jax.remat
    def _remat_topk(x_):
      return moe.top_k_dense_vjp(x_, 8, 128)

    for dtype in (jnp.float32, jnp.bfloat16):
      x = jax.random.normal(kx, (4, 64, 128), dtype)
      cot = jax.random.normal(kg, (4, 64, 8), dtype)

      def ref_fn(x_, cot_=cot):
        w, idx = jax.lax.top_k(x_, 8)
        return jnp.sum(w.astype(jnp.float32) * cot_.astype(jnp.float32)), (w, idx)

      def dense_fn(x_, cot_=cot):
        w, idx = _remat_topk(x_)
        return jnp.sum(w.astype(jnp.float32) * cot_.astype(jnp.float32)), (w, idx)

      j_ref = jax.jit(jax.value_and_grad(ref_fn, has_aux=True))
      j_dense = jax.jit(jax.value_and_grad(dense_fn, has_aux=True))
      (_, (w_ref, idx_ref)), gx_ref = j_ref(x)
      (_, (w_den, idx_den)), gx_den = j_dense(x)
      np.testing.assert_array_equal(np.asarray(w_den, np.float32), np.asarray(w_ref, np.float32))
      np.testing.assert_array_equal(np.asarray(idx_den), np.asarray(idx_ref))
      np.testing.assert_array_equal(np.asarray(gx_den, np.float32), np.asarray(gx_ref, np.float32))

  def test_top_k_dense_vjp_rejects_mismatched_num_classes(self):
    """`num_classes` sizes the dense VJP and the saved uint8 indices, so it must be the logits' last dim."""
    with self.assertRaisesRegex(ValueError, r"num_classes=256 must equal x.shape\[-1\]=128"):
      moe.top_k_dense_vjp(jnp.zeros((4, 128), jnp.float32), 8, 256, True)

  @_requires_lineage_kernels
  def test_exact_topk_gather_reduce_tc_interpret_and_parity(self):
    """Verifies `exact_topk_gather_reduce_tc` Pallas `interpret=True` & reference bit-exactness across block counts."""
    from maxtext.experimental.lineage import ops as lineage_ops  # pylint: disable=import-outside-toplevel

    top_k = 8
    # Exercise num_blocks = 1 (64), 3 (192) and 8 (1024). Only the last one has more blocks than output
    # buffers (4) and SMEM ring slots (4), so it is the one that runs the buffer-reuse and ring-refill steps of the
    # steady-state loop, as every production shape does.
    for idx, (num_tokens, num_blocks) in enumerate(((64, 1), (192, 3), (1024, 8))):
      for out_2d in (False, True):
        block_tokens = lineage_ops._exact_topk_block_tokens(  # pylint: disable=protected-access
            num_tokens, top_k, 16, 128, jnp.bfloat16, out_2d=out_2d
        )
        self.assertEqual(num_tokens // block_tokens, num_blocks, f"num_tokens={num_tokens} out_2d={out_2d}")
      k_x, k_r = jax.random.split(jax.random.PRNGKey(700 + idx))
      _, sort_indices, _, _ = _random_routing(k_r, num_tokens, _E, top_k)
      token_indices = (sort_indices // top_k).astype(jnp.int32)
      x = jax.random.normal(k_x, (num_tokens * top_k, 16, 128), jnp.bfloat16)

      self.assertTrue(lineage_ops.can_use_exact_topk_gather_reduce_tc(num_tokens, top_k, 16, 128, jnp.bfloat16))
      src_rows = lineage_ops.exact_topk_gather_reduce_tc_src_rows(token_indices)
      out_ref = lineage_ops.exact_topk_gather_reduce_tc(
          x, src_rows, num_out_tokens=num_tokens, top_k=top_k, interpret=False
      )
      out_interp = lineage_ops.exact_topk_gather_reduce_tc(
          x, src_rows, num_out_tokens=num_tokens, top_k=top_k, interpret=True
      )
      out_2d_ref = lineage_ops.exact_topk_gather_reduce_tc(
          x, src_rows, num_out_tokens=num_tokens, top_k=top_k, out_2d=True, interpret=False
      )
      out_2d_interp = lineage_ops.exact_topk_gather_reduce_tc(
          x, src_rows, num_out_tokens=num_tokens, top_k=top_k, out_2d=True, interpret=True
      )
      # Explicit left-to-right f32 summation per token in buffer order:
      x_f32 = np.asarray(x, np.float32)
      tok_np = np.asarray(token_indices)
      expected = np.zeros((num_tokens, 16, 128), np.float32)
      counts = np.zeros((num_tokens,), np.int32)
      for s, t in enumerate(tok_np):
        if counts[t] == 0:
          expected[t] = x_f32[s]
        else:
          expected[t] = expected[t] + x_f32[s]
        counts[t] += 1
      expected_bf16 = np.asarray(jnp.asarray(expected, jnp.bfloat16), np.float32)
      np.testing.assert_array_equal(
          np.asarray(out_ref, np.float32), expected_bf16, err_msg=f"ref num_tokens={num_tokens}"
      )
      np.testing.assert_array_equal(
          np.asarray(out_interp, np.float32), expected_bf16, err_msg=f"interp num_tokens={num_tokens}"
      )
      self.assertEqual(out_2d_interp.shape, (num_tokens, 16 * 128))
      np.testing.assert_array_equal(
          np.asarray(out_2d_ref, np.float32),
          expected_bf16.reshape(num_tokens, 16 * 128),
          err_msg=f"ref_2d num_tokens={num_tokens}",
      )
      np.testing.assert_array_equal(
          np.asarray(out_2d_interp, np.float32),
          expected_bf16.reshape(num_tokens, 16 * 128),
          err_msg=f"interp_2d num_tokens={num_tokens}",
      )

  def test_relayout_2d_to_3d_pallas_interpret(self):
    """Verifies `relayout_2d_to_3d_pallas(..., interpret=True)` bit-exactness on fp8 tokens."""
    from maxtext.experimental.lineage.gmmv2 import relayout  # pylint: disable=import-outside-toplevel

    k_fp8, _ = jax.random.split(jax.random.PRNGKey(808))
    x_fp8 = jax.random.normal(k_fp8, (512, 1024), jnp.float32).astype(jnp.float8_e4m3fn)
    for tm in (128, 512):
      out_fp8 = relayout.relayout_2d_to_3d_pallas(x_fp8, block_tokens=tm, interpret=True)
      self.assertEqual(out_fp8.shape, (512, 8, 128))
      np.testing.assert_array_equal(np.asarray(out_fp8, np.float32), np.asarray(x_fp8.reshape(512, 8, 128), np.float32))

  @_requires_lineage_kernels
  def test_inv_perm_src_rows_exact_topk_parity(self):
    """Verifies `_inv_perm_src_rows` groups exact token slots in canonical k=0..top_k-1 order for the exact combine."""
    from maxtext.experimental.lineage import ops as lineage_ops  # pylint: disable=import-outside-toplevel

    top_k = 8
    num_tokens = 64
    _, sort_indices, _, _ = _random_routing(jax.random.PRNGKey(809), num_tokens, _E, top_k)
    token_indices = (sort_indices // top_k).astype(jnp.int32)
    inv_rows = jax.jit(moe_fused_gmm3d._inv_perm_src_rows)(sort_indices)  # pylint: disable=protected-access
    # Every group `[t*top_k : (t+1)*top_k]` must map back to token `t` and cover all `C` slots bijectively.
    mapped_tokens = np.asarray(token_indices)[np.asarray(inv_rows)].reshape(num_tokens, top_k)
    expected_tokens = np.broadcast_to(np.arange(num_tokens, dtype=np.int32)[:, None], (num_tokens, top_k))
    np.testing.assert_array_equal(mapped_tokens, expected_tokens)
    np.testing.assert_array_equal(np.sort(np.asarray(inv_rows)), np.arange(num_tokens * top_k, dtype=np.int32))

    x_slots = jax.random.normal(jax.random.PRNGKey(810), (num_tokens * top_k, 16, 128), jnp.bfloat16)
    sort_rows = lineage_ops.exact_topk_gather_reduce_tc_src_rows(token_indices)
    y_inv = lineage_ops.exact_topk_gather_reduce_tc(
        x_slots, inv_rows, num_out_tokens=num_tokens, top_k=top_k, out_2d=True, interpret=True
    )
    y_srt = lineage_ops.exact_topk_gather_reduce_tc(
        x_slots, sort_rows, num_out_tokens=num_tokens, top_k=top_k, out_2d=True, interpret=True
    )
    self.assertLess(_rel_err(y_inv, y_srt), 1e-3)

  def test_quantize_relayout_2d_to_3d_pallas_interpret(self):
    """Verifies `quantize_relayout_2d_to_3d_pallas(..., interpret=True)` matches `static_quantize` bit for bit.

    Covers a power-of-two scale and `fixed,-256,256` (256 / 448), whose reciprocal is not exact in f32.
    """
    from maxtext.experimental.lineage.gmmv2 import relayout  # pylint: disable=import-outside-toplevel

    kx, _ = jax.random.split(jax.random.PRNGKey(1101))
    x_bf16 = (jax.random.normal(kx, (512, 1024), jnp.float32) * 8.0).astype(jnp.bfloat16)
    for scale in (0.5, 256.0 / 448.0):
      ref_static = moe_fused_gmm3d.static_quantize(x_bf16, jnp.float8_e4m3fn, scale).reshape(512, 8, 128)
      for tm in (128, 512):
        out_static = relayout.quantize_relayout_2d_to_3d_pallas(
            x_bf16, jnp.float8_e4m3fn, scale, block_tokens=tm, interpret=True
        )
        np.testing.assert_array_equal(
            np.asarray(out_static, np.float32),
            np.asarray(ref_static, np.float32),
            err_msg=f"static scale={scale} tm={tm}",
        )

  @_requires_lineage_kernels
  def test_fused_moe_experts_kernel_path_lowers_on_tpu7x(self):
    """Lowers `fused_moe_experts(..., use_reference=False)` fwd + bwd on TPU7x for the legacy and shipped kernels."""
    tpu7x = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    # emb_dim=2048 gives [C, 16, 128] bf16 rows: `exact_topk_combine` needs D // 128 to be a multiple of the 16 bf16
    # sublanes, and falls back to `ragged_gather_reduce_tc` otherwise.
    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), (), abstract_device=tpu7x)):
      for sched_mode, gmm_comb, split_bwd, split_dw, sc_gather, exact_comb, inv_comb, relayout_x, preq_dy in (
          # Legacy kernels: linear_combine_fwd forward and gate_bwd_fused backward.
          (0, False, False, False, False, False, False, True, False),
          # The kernel options of the Qwen3-235B v7x training config.
          (17, True, True, True, True, True, False, True, True),
      ):
        p_tpu = moe_fused_gmm3d.FusedGmm3dParams(
            num_experts=4,
            top_k=8,
            emb_dim=2048,
            mlp_dim=512,
            act_qtype=jnp.float8_e4m3fn,
            weight_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
            act_scale=0.5,
            weight_scale=0.5,
            gate_tile_m=256,
            gate_tile_k=1024,
            dgrad_tile_rows=256,
            dgrad_bucket_rows=128,
            dgrad_tile_n=512,
            dgrad_tile_k=1024,
            dx_tile_m=256,
            dx_tile_k=1024,
            dx_tile_n=1024,
            dw_tile_k=1024,
            use_gmm_linear_combine=gmm_comb,
            split_gate_bwd=split_bwd,
            split_dw_gate=split_dw,
            prequant_dy=preq_dy,
            early_dwo_rs=True,
            sc_routed_gather=sc_gather,
            exact_topk_combine=exact_comb,
            exact_topk_out_2d=exact_comb,
            inv_perm_combine=inv_comb,
            relayout_x_2d_to_3d=relayout_x,
            fused_quant_relayout=True,
            overlap_dcoeffs_scatter=True,
            wgrad_schedule_mode=sched_mode,
            use_reference=False,
        )

        def moe_fn(x_, wi_, wo_, c_, s_, g_, pp=p_tpu):
          return moe_fused_gmm3d.fused_moe_experts(pp, x_, wi_, wo_, c_, s_, g_)

        if sched_mode == 17 and split_dw:
          moe_fn = jax.checkpoint(moe_fn, policy=jax.checkpoint_policies.nothing_saveable)
        aot_moe = (
            jax.jit(
                jax.value_and_grad(
                    lambda x_, wi_, wo_, c_, s_, g_, fn=moe_fn: jnp.sum(fn(x_, wi_, wo_, c_, s_, g_).astype(jnp.float32)),
                    argnums=(0, 1, 2, 3),
                )
            )
            .trace(
                jax.ShapeDtypeStruct((256, 2048), jnp.bfloat16),
                jax.ShapeDtypeStruct((4 * 2048, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((4 * 512, 2048), jnp.bfloat16),
                jax.ShapeDtypeStruct((256 * 8, 1), jnp.float32),
                jax.ShapeDtypeStruct((256 * 8,), jnp.int32),
                jax.ShapeDtypeStruct((4,), jnp.int32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn("tpu_custom_call", aot_moe, f"sched_mode={sched_mode}")
        if sched_mode == 17 and split_dw:
          self.assertIn("quantize_relayout_2d_to_3d", aot_moe, f"sched_mode={sched_mode}")

    # The kernel backward's weight-gradient reduce-scatters (`_compute_dwo`, `_rs_wi_half` + concat) only exist
    # with FSDP gather axes, so also lower the shipped options (the last row above) inside a 4-device `shard_map`
    # with the flat weights sharded on fsdp.
    fsdp_mesh = jax.sharding.AbstractMesh((4,), ("fsdp",), abstract_device=tpu7x)
    p_fsdp = dataclasses.replace(p_tpu, wi_gather_axes=("fsdp",), wo_gather_axes=("fsdp",))
    spec = jax.sharding.PartitionSpec

    def sharded(shape, dtype, s):
      return jax.ShapeDtypeStruct(shape, dtype, sharding=jax.sharding.NamedSharding(fsdp_mesh, s))

    def fsdp_loss(x_, wi_, wo_, c_, s_, g_):
      def local_loss(x_l, wi_l, wo_l, c_l, s_l, g_l):
        y = moe_fused_gmm3d.fused_moe_experts(p_fsdp, x_l, wi_l, wo_l, c_l, s_l, g_l)
        return jax.lax.psum(jnp.sum(y.astype(jnp.float32)), "fsdp")

      return jax.shard_map(
          local_loss,
          mesh=fsdp_mesh,
          in_specs=(spec("fsdp"), spec("fsdp"), spec("fsdp"), spec("fsdp"), spec("fsdp"), spec()),
          out_specs=spec(),
      )(x_, wi_, wo_, c_, s_, g_)

    with jax.sharding.use_abstract_mesh(fsdp_mesh):
      aot_fsdp = (
          jax.jit(jax.value_and_grad(fsdp_loss, argnums=(0, 1, 2, 3)))
          .trace(
              sharded((4 * 256, 2048), jnp.bfloat16, spec("fsdp")),
              sharded((4 * 2048, 1024), jnp.bfloat16, spec("fsdp")),
              sharded((4 * 512, 2048), jnp.bfloat16, spec("fsdp")),
              sharded((4 * 256 * 8, 1), jnp.float32, spec("fsdp")),
              sharded((4 * 256 * 8,), jnp.int32, spec("fsdp")),
              sharded((4,), jnp.int32, spec()),
          )
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
    self.assertIn("tpu_custom_call", aot_fsdp)
    self.assertIn("reduce_scatter", aot_fsdp)

    # Also lower the EP (Ring-of-Experts) kernel path with RaggedGatherReduceMetadata and jax.checkpoint.
    ep_mesh = jax.sharding.AbstractMesh((2, 2), ("fsdp", "expert"), abstract_device=tpu7x)
    p_ep = dataclasses.replace(
        p_fsdp, top_k=2, exact_topk_combine=False, save_reduce_meta=False, use_gmm_linear_combine=True
    )

    def sharded_ep(shape, dtype, s):
      return jax.ShapeDtypeStruct(shape, dtype, sharding=jax.sharding.NamedSharding(ep_mesh, s))

    for use_precomputed_meta in (True, False):

      def ep_loss(x_, wi_, wo_, tw_, ti_, _use_precomputed=use_precomputed_meta):
        def local_fn(x_l, wi_l, wo_l, tw_l, ti_l):
          def ep_ag(z):
            return jax.lax.all_gather(z, "expert", axis=0, tiled=True)

          _, _, _, tc_r = ragged_sort_tc.ring_ragged_sort_tc(
              x_l,
              ep_ag(ti_l),
              8,
              2,
              "expert",
              2,
              buffer_size=192,
              gather_block_size=16,
              reduce_block_size=16,
              window_routing=True,
              skip_gather=True,
          )
          w_rows = ragged_sort_tc.tc_buffer_row_weights(tc_r, jnp.ravel(ep_ag(tw_l)), 192)
          y3d = moe_fused_gmm3d.fused_moe_experts_ep(
              p_ep,
              x_l.reshape(-1, 2048 // 128, 128),
              wi_l,
              wo_l,
              w_rows[:, None],
              tc_r.token_ids_sorted,
              jnp.full((4,), 32, jnp.int32),
              tc_r.count,
              ep_axis_name="expert",
              ep_ag_fn=ep_ag,
              precomputed_reduce_meta=tc_r.reduce_meta if _use_precomputed else None,
          )
          out = jax.lax.psum_scatter(y3d, "expert", scatter_dimension=0, tiled=True)
          return jax.lax.psum(jnp.sum(out.astype(jnp.float32)), ("fsdp", "expert"))

        body = jax.checkpoint(local_fn, policy=jax.checkpoint_policies.nothing_saveable)
        return jax.shard_map(
            body,
            mesh=ep_mesh,
            in_specs=(
                spec(("fsdp", "expert")),
                spec(("expert", "fsdp")),
                spec(("expert", "fsdp")),
                spec(("fsdp", "expert")),
                spec(("fsdp", "expert")),
            ),
            out_specs=spec(),
            check_vma=False,
        )(x_, wi_, wo_, tw_, ti_)

      with jax.sharding.use_abstract_mesh(ep_mesh):
        aot_ep = (
            jax.jit(jax.value_and_grad(ep_loss, argnums=(0, 1, 2, 3)))
            .trace(
                sharded_ep((4 * 64, 2048), jnp.bfloat16, spec(("fsdp", "expert"))),
                sharded_ep((2 * 4 * 2048, 1024), jnp.bfloat16, spec(("expert", "fsdp"))),
                sharded_ep((2 * 4 * 512, 2048), jnp.bfloat16, spec(("expert", "fsdp"))),
                sharded_ep((4 * 64, 2), jnp.float32, spec(("fsdp", "expert"))),
                sharded_ep((4 * 64, 2), jnp.int32, spec(("fsdp", "expert"))),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
      self.assertIn("tpu_custom_call", aot_ep)
      self.assertIn("reduce_scatter", aot_ep)

  def test_overlap_dcoeffs_scatter_and_packed_routing_sort_parity(self):
    """`overlap_dcoeffs_scatter` + `moe_packed_routing_sort` (both read on CPU) match the default fwd + all grads."""
    # Lower actual `RoutedMoE` forward with `moe_packed_routing_sort=True` to verify packed u32 sort wiring!
    cfg_ps = _make_config(True, "bfloat16", True, moe_packed_routing_sort=True)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ps), cfg_ps.mesh_axes)
    m_ps = self._build(cfg_ps, mesh, True)
    nnx.pop(m_ps, nnx.Intermediate)
    gdef_ps, p_ps, rest_ps = nnx.split(m_ps, nnx.Param, ...)
    batch = int(cfg_ps.per_device_batch_size) * jax.device_count()
    x_ps = jnp.zeros((batch, cfg_ps.max_target_length, _D), jnp.bfloat16)
    with mesh, nn_partitioning.axis_rules(cfg_ps.logical_axis_rules):
      aot_packed_sort = jax.jit(lambda p_, x_: nnx.merge(gdef_ps, p_, rest_ps)(x_)[0]).lower(p_ps, x_ps).as_text()
    self.assertIn('"stablehlo.sort"', aot_packed_sort)
    self.assertIn("is_stable = false", aot_packed_sort)
    self.assertIn("ui32>", aot_packed_sort)

    # Full 4-device FSDP `RoutedMoE` forward + all gradients.
    cfg_base = _make_config(True, "bfloat16", True)
    m_base = self._build(cfg_base, mesh, True)
    kx, kc = jax.random.split(jax.random.PRNGKey(1102))
    x = jax.random.normal(kx, (batch, cfg_base.max_target_length, _D), jnp.bfloat16)
    cot = jax.random.normal(kc, x.shape, jnp.float32)
    y_base, g_base, gx_base = self._run(cfg_base, mesh, m_base, x, cot)

    cfg_w11 = _make_config(
        True,
        "bfloat16",
        True,
        moe_fused_gmm3d_overlap_dcoeffs_scatter=True,
        moe_packed_routing_sort=True,
    )
    m_w11 = self._build(cfg_w11, mesh, True)
    y_w11, g_w11, gx_w11 = self._run(cfg_w11, mesh, m_w11, x, cot)
    np.testing.assert_array_equal(y_w11, y_base)
    np.testing.assert_array_equal(gx_w11, gx_base)
    for k, g_base_k in g_base.items():
      np.testing.assert_allclose(
          np.asarray(g_w11[k], np.float32), np.asarray(g_base_k, np.float32), rtol=1e-5, atol=1e-5, err_msg=k
      )

  def test_decoder_layer_input_unalias_bitwise_parity(self):
    """Verifies `decoder_layer_input_unalias` preserves exact bf16 outputs and grads under remat + offload."""
    from maxtext.common import common_types  # pylint: disable=g-import-not-at-top,import-outside-toplevel
    from maxtext.models import qwen3  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    extra_layer_kw = {
        "base_emb_dim": _D,
        "emb_dim": _D,
        "base_mlp_dim": _F,
        "base_moe_mlp_dim": _F,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 2,
        "num_query_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 64,
        "mlp_dim": _F,
        "moe_mlp_dim": _F,
        "attention": "dot_product",
        "use_qk_norm": True,
        "rope_max_timescale": 1_000_000,
        "normalization_layer_epsilon": 1e-6,
        "per_device_batch_size": 2.0,
        "max_target_length": 32,
        "moe_flat_fsdp_weights": True,
        "remat_policy": "custom",
        "decoder_layer_input": "offload",
    }
    cfg0 = _make_config(True, "bfloat16", False, decoder_layer_input_unalias=False, **extra_layer_kw)
    cfg1 = _make_config(True, "bfloat16", False, decoder_layer_input_unalias=True, **extra_layer_kw)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg0), cfg0.mesh_axes)
    with mesh, nn_partitioning.axis_rules(cfg0.logical_axis_rules):
      layer0 = qwen3.Qwen3MoeDecoderLayer(cfg0, mesh, common_types.MODEL_MODE_TRAIN, None, nnx.Rngs(params=0))
      layer1 = qwen3.Qwen3MoeDecoderLayer(cfg1, mesh, common_types.MODEL_MODE_TRAIN, None, nnx.Rngs(params=0))

    batch = int(cfg0.per_device_batch_size) * jax.device_count()
    seq = cfg0.max_target_length
    kx, kc = jax.random.split(jax.random.PRNGKey(1803))
    x = jax.random.normal(kx, (batch, seq, _D), jnp.bfloat16)
    cot = jax.random.normal(kc, (batch, seq, _D), jnp.float32)
    seg = jnp.ones((batch, seq), jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq))

    def eval_remat_scan(cfg, layer):
      nnx.pop(layer, nnx.Intermediate)
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
      policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=list(cfg.tensors_on_device),
          names_which_can_be_offloaded=list(cfg.tensors_to_offload),
          offload_src="device",
          offload_dst="pinned_host",
      )

      @functools.partial(jax.checkpoint, policy=policy)
      def ckpt_layer(p_, x_):
        m = nnx.merge(graphdef, p_, rest)
        y, _ = m(x_, seg, pos, deterministic=True, model_mode=common_types.MODEL_MODE_TRAIN)
        return y

      def loss_fn(p_, x_):
        def body(carry, _):
          return ckpt_layer(p_, carry), None

        y, _ = jax.lax.scan(body, x_, None, length=2)
        return jnp.sum(y.astype(jnp.float32) * cot), y

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        jitted = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
        hlo = jitted.lower(params, x).as_text()
        (_, y), (gp, gx) = jitted(params, x)
      return np.asarray(y, np.float32), _state_dict(gp), np.asarray(gx, np.float32), hlo

    y0, gp0, gx0, hlo0 = eval_remat_scan(cfg0, layer0)
    y1, gp1, gx1, hlo1 = eval_remat_scan(cfg1, layer1)
    np.testing.assert_array_equal(y1, y0)
    np.testing.assert_array_equal(gx1, gx0)
    for k, v0 in gp0.items():
      np.testing.assert_array_equal(gp1[k], v0, err_msg=f"grad {k}")
    # Differentiated remat emits an optimization barrier with the flag off too, so compare the counts.
    self.assertGreater(hlo1.count("optimization_barrier"), hlo0.count("optimization_barrier"))

  def test_moe_tc_routing_offload_free_bitwise_parity(self):
    """`moe_tc_routing_offload_free=True` matches `False` bit-for-bit in fwd+bwd and omits bincount scatter."""
    cfg0 = _make_config(
        True,
        "bfloat16",
        True,
        moe_packed_routing_sort=True,
        moe_tc_routing_offload_free=False,
        load_balance_loss_weight=0.01,
    )
    cfg1 = _make_config(
        True,
        "bfloat16",
        True,
        moe_packed_routing_sort=True,
        moe_tc_routing_offload_free=True,
        load_balance_loss_weight=0.01,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg0), cfg0.mesh_axes)
    m0 = self._build(cfg0, mesh, True)
    m1 = self._build(cfg1, mesh, True)
    batch = int(cfg0.per_device_batch_size) * jax.device_count()
    kx, kc = jax.random.split(jax.random.PRNGKey(77), 2)
    x = jax.random.normal(kx, (batch, cfg0.max_target_length, _D), jnp.bfloat16)
    cot = jax.random.normal(kc, x.shape, jnp.float32)

    def eval_with_lb(cfg, model):
      nnx.pop(model, nnx.Intermediate)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss_fn(p_, x_):
        mm = nnx.merge(graphdef, p_, rest)
        y, lb, _ = mm(x_)
        lb_term = jnp.float32(0.0) if lb is None else lb.astype(jnp.float32)
        return jnp.sum(y.astype(jnp.float32) * cot) + lb_term, (y, lb_term)

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        fwd_hlo = jax.jit(lambda p_, x_: loss_fn(p_, x_)[1]).lower(params, x).as_text()
        jitted = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
        (_, (y, lb)), (gp, gx) = jitted(params, x)
      return np.asarray(y, np.float32), float(lb), _state_dict(gp), np.asarray(gx, np.float32), fwd_hlo

    y0, lb0, gp0, gx0, hlo0 = eval_with_lb(cfg0, m0)
    y1, lb1, gp1, gx1, hlo1 = eval_with_lb(cfg1, m1)
    np.testing.assert_array_equal(y1, y0)
    self.assertEqual(lb1, lb0)
    np.testing.assert_array_equal(gx1, gx0)
    for k, v0 in gp0.items():
      np.testing.assert_array_equal(np.asarray(gp1[k], np.float32), np.asarray(v0, np.float32), err_msg=f"grad {k}")
    # CPU `_ref_fwd` has 1 combine scatter; `moe_tc_routing_offload_free=True` removes the bincount scatter (-1),
    # removes the `weights_flat` gather (-1), and emits a 2-operand `(ui32, f32)` co-sort.
    self.assertEqual(hlo1.count('"stablehlo.scatter"'), hlo0.count('"stablehlo.scatter"') - 1)
    self.assertEqual(hlo1.count('"stablehlo.gather"'), hlo0.count('"stablehlo.gather"') - 1)
    self.assertIn("(tensor<128xui32>, tensor<128xf32>)", hlo1)

  def test_moe_packed_routing_maps_config_validation(self):
    """`moe_packed_routing_maps` needs the routing custom VJPs and joins the custom remat policy as a location."""
    common = {"remat_policy": "custom", "router_topk_matmul_vjp": True, "moe_packed_routing_sort": True}
    cfg = _make_config(True, "bfloat16", True, **common, moe_packed_routing_maps="device")
    self.assertIn("moe_packed_routing_maps", cfg.tensors_on_device)
    self.assertNotIn("moe_packed_routing_maps", cfg.tensors_to_offload)
    self.assertNotIn("context_device", cfg.tensors_on_device)
    self.assertNotIn("context_offload", cfg.tensors_to_offload)
    cfg_offload = _make_config(True, "bfloat16", True, **common, moe_packed_routing_maps="offload")
    self.assertIn("moe_packed_routing_maps", cfg_offload.tensors_to_offload)
    self.assertNotIn("moe_packed_routing_maps", cfg_offload.tensors_on_device)
    # router_topk_matmul_vjp and moe_packed_routing_sort default to False.
    with self.assertRaisesRegex(ValueError, "router_topk_matmul_vjp=True"):
      _make_config(
          True, "bfloat16", True, remat_policy="custom", moe_packed_routing_sort=True, moe_packed_routing_maps="device"
      )
    with self.assertRaisesRegex(ValueError, "moe_packed_routing_sort=True"):
      _make_config(
          True, "bfloat16", True, remat_policy="custom", router_topk_matmul_vjp=True, moe_packed_routing_maps="device"
      )
    with self.assertRaisesRegex(ValueError, "remat_policy='custom'"):
      _make_config(
          True,
          "bfloat16",
          True,
          remat_policy="full",
          router_topk_matmul_vjp=True,
          moe_packed_routing_sort=True,
          moe_packed_routing_maps="device",
      )
    # The ring-of-experts ragged sort bypasses the packed routing sort and does not save its routing.
    with self.assertRaisesRegex(ValueError, "use_ring_of_experts=True with use_ragged_sort=True"):
      _make_config(
          False,
          "float32",
          False,
          **common,
          moe_packed_routing_maps="device",
          use_ring_of_experts=True,
          use_ragged_sort=True,
          ici_fsdp_parallelism=2,
          ici_expert_parallelism=2,
      )

  def test_moe_packed_routing_maps_rejects_unsaved_routers(self):
    """The config rejects DeepSeek-V3-style, Gemma 4 and random routing, which would recompute the top-k selection."""
    cfg = _make_config(
        False,
        "float32",
        False,
        remat_policy="custom",
        router_topk_matmul_vjp=True,
        moe_packed_routing_sort=True,
        moe_packed_routing_maps="device",
    )
    for overrides in (
        {"model_name": "deepseek3-test"},
        {"decoder_block": DecoderBlockType.GEMMA4},
        {"use_random_routing": True},
    ):
      config = _ConfigWithOverrides(cfg, **overrides)
      with self.subTest(**overrides), self.assertRaisesRegex(ValueError, "moe_packed_routing_maps does not support"):
        config_types._validate_moe_packed_routing_maps(config)  # pylint: disable=protected-access

  def test_moe_packed_routing_maps_saves_argsort_fallback(self):
    """With forced routing (no packed routing sort), the argsort routing is saved under `moe_packed_routing_maps`."""
    cfg = _make_config(
        False,
        "float32",
        False,
        remat_policy="custom",
        router_topk_matmul_vjp=True,
        moe_packed_routing_sort=True,
        moe_packed_routing_maps="device",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = self._build(cfg, mesh, False)
    batch, seq_len = 2, 16
    x = jnp.zeros((batch, seq_len, _D), jnp.float32)
    logits = jax.random.normal(jax.random.PRNGKey(5), (batch, seq_len, _E), jnp.float32)
    forced = jnp.broadcast_to(jnp.arange(_K, dtype=jnp.int32), (batch, seq_len, _K))

    def sorted_selected_experts(x_, logits_):
      return model.permute(x_, logits_, None, forced_routed_experts=forced)[1]

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      jaxpr = jax.make_jaxpr(sorted_selected_experts)(x, logits)
    self.assertIn((moe.MOE_PACKED_ROUTING_MAPS, (batch * seq_len * _K,)), _checkpoint_names(jaxpr.jaxpr))

  def test_moe_packed_routing_maps_under_custom_remat(self):
    """`moe_packed_routing_maps` 'device' and 'offload' are bit-exact and eliminate the remat sorts.

    Host offload is a no-op on CPU, so for 'offload' the test checks the host transfers in the traced program.
    """
    common = {
        "remat_policy": "custom",
        "router_topk_matmul_vjp": True,
        "moe_packed_routing_sort": True,
        "moe_tc_routing_offload_free": True,
        "load_balance_loss_weight": 0.01,
    }
    cfgs = {
        loc: _make_config(True, "bfloat16", True, **common, moe_packed_routing_maps=loc)
        for loc in ("remat", "device", "offload")
    }
    cfg0 = cfgs["remat"]
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg0), cfg0.mesh_axes)
    m0 = self._build(cfg0, mesh, True)
    batch = int(cfg0.per_device_batch_size) * jax.device_count()
    kx, kc = jax.random.split(jax.random.PRNGKey(91), 2)
    x = jax.random.normal(kx, (batch, cfg0.max_target_length, _D), jnp.bfloat16)
    cot = jax.random.normal(kc, x.shape, jnp.float32)

    def eval_remat(cfg, model):
      nnx.pop(model, nnx.Intermediate)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)
      policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=cfg.tensors_on_device or [],
          names_which_can_be_offloaded=cfg.tensors_to_offload or [],
          offload_src="device",
          offload_dst="pinned_host",
      )

      @functools.partial(jax.checkpoint, policy=policy)
      def layer_fn(p_, x_):
        mm = nnx.merge(graphdef, p_, rest)
        y, lb, _ = mm(x_)
        lb_term = jnp.float32(0.0) if lb is None else lb.astype(jnp.float32)
        return y, lb_term

      def loss_fn(p_, x_):
        def scan_body(carry, _):
          xc, lbc = carry
          yn, lbn = layer_fn(p_, xc)
          return (yn, lbc + lbn), None

        (y, lb_term), _ = jax.lax.scan(scan_body, (x_, jnp.float32(0.0)), xs=None, length=2)
        return jnp.sum(y.astype(jnp.float32) * cot) + lb_term, (y, lb_term)

      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        vg = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
        num_device_puts = str(jax.make_jaxpr(vg)(params, x)).count("device_put")
        bwd_hlo = jax.jit(vg).lower(params, x).as_text()
        (_, (y, lb)), (gp, gx) = jax.jit(vg)(params, x)
      y, gx = np.asarray(y, np.float32), np.asarray(gx, np.float32)
      return y, float(lb), _state_dict(gp), gx, bwd_hlo, num_device_puts

    y0, lb0, gp0, gx0, hlo0, puts0 = eval_remat(cfg0, m0)
    for loc in ("device", "offload"):
      with self.subTest(location=loc):
        y1, lb1, gp1, gx1, hlo1, puts1 = eval_remat(cfgs[loc], self._build(cfgs[loc], mesh, True))
        np.testing.assert_array_equal(y1, y0)
        self.assertEqual(lb1, lb0)
        np.testing.assert_array_equal(gx1, gx0)
        for k, v0 in gp0.items():
          np.testing.assert_array_equal(np.asarray(gp1[k], np.float32), np.asarray(v0, np.float32), err_msg=f"grad {k}")
        # With the routing saved, the backward of the scanned layer no longer re-sorts: both the `top_k` sort and
        # the packed routing sort drop out of the rematerialized computation.
        self.assertLess(hlo1.count("stablehlo.sort"), hlo0.count("stablehlo.sort"))
        # 'offload' moves each saved routing tensor to pinned host and back; 'device' adds no transfers.
        if loc == "offload":
          self.assertGreater(puts1, puts0)
        else:
          self.assertEqual(puts1, puts0)

  def test_ring_of_experts_ep_fused_gmm3d_parity_and_validation(self):
    """`moe_use_fused_gmm3d` under Ring-of-Experts (`EP=2, FSDP=2`) matches unfused ROE and rejects bad configs."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    ep_overrides = {
        "ici_expert_parallelism": 2,
        "ici_fsdp_parallelism": 2,
        "use_ring_of_experts": True,
        "use_ragged_sort": True,
        "moe_tc_ragged_sort": True,
        "moe_tc_window_routing": True,
        "ragged_buffer_factor": 1.75,
        "moe_tc_ragged_gather_block_size": 16,
        "moe_tc_ragged_reduce_block_size": 16,
    }
    ref_overrides = {
        "ici_expert_parallelism": 2,
        "ici_fsdp_parallelism": 2,
        "use_ring_of_experts": True,
        "use_ragged_sort": False,
        "moe_flat_fsdp_weights": False,
    }
    for dtype, fused_quantized, tol_y, tol_grad, tag in (
        ("float32", False, 1e-4, 1e-4, "roe ep f32"),
        ("bfloat16", True, 0.15, 0.2, "roe ep fp8 vs f32"),
    ):
      with self.subTest(tag=tag):
        cfg_ref = _make_config(False, "float32", False, **ref_overrides)
        cfg_fused = _make_config(True, dtype, fused_quantized, **ep_overrides)
        mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)
        ref = self._build(cfg_ref, mesh, False)
        fused = self._build(cfg_fused, mesh, fused_quantized)
        wi_0 = np.asarray(ref.wi_0.value, np.float32).reshape(_E, _D, _F)
        wi_1 = np.asarray(ref.wi_1.value, np.float32).reshape(_E, _D, _F)
        fused.wi.value = jnp.asarray(np.concatenate([wi_0, wi_1], axis=-1).reshape(_E * _D, 2 * _F), fused.wi.value.dtype)
        fused.wo.value = jnp.asarray(np.asarray(ref.wo.value, np.float32).reshape(_E * _F, _D), fused.wo.value.dtype)
        fused.gate.kernel.value = jnp.asarray(ref.gate.kernel.value)

        batch = int(cfg_ref.per_device_batch_size) * jax.device_count()
        key_x, key_c = jax.random.split(jax.random.PRNGKey(13))
        x = jax.random.normal(key_x, (batch, cfg_ref.max_target_length, _D), jnp.float32)
        cot = jax.random.normal(key_c, x.shape, jnp.float32)

        y_ref, g_ref, gx_ref = self._run(cfg_ref, mesh, ref, x.astype(cfg_ref.dtype), cot)
        y_fused, g_fused, gx_fused = self._run(cfg_fused, mesh, fused, x.astype(cfg_fused.dtype), cot)

        dwi_ref = np.concatenate(
            [
                np.asarray(_find(g_ref, "wi_0"), np.float32).reshape(_E, _D, _F),
                np.asarray(_find(g_ref, "wi_1"), np.float32).reshape(_E, _D, _F),
            ],
            axis=-1,
        ).reshape(_E * _D, 2 * _F)
        dwo_ref = np.asarray(_find(g_ref, "wo"), np.float32).reshape(_E * _F, _D)
        for name, a, b, tol in (
            ("y", y_fused, y_ref, tol_y),
            ("dx", gx_fused, gx_ref, tol_grad),
            ("dwi", np.asarray(_find(g_fused, "wi"), np.float32).reshape(_E * _D, 2 * _F), dwi_ref, tol_grad),
            ("dwo", np.asarray(_find(g_fused, "wo"), np.float32).reshape(_E * _F, _D), dwo_ref, tol_grad),
            (
                "dgate",
                np.asarray(_find(g_fused, "gate", "kernel"), np.float32),
                np.asarray(_find(g_ref, "gate", "kernel"), np.float32),
                tol_grad,
            ),
        ):
          rel = _rel_err(a, b)
          self.assertTrue(np.isfinite(a).all(), f"[{tag}] {name} has non-finite values")
          self.assertLess(rel, tol, f"[{tag}] {name}: rel_l2={rel:.3e} >= tol={tol}")

    # Invalid ROE fused_gmm3d configs must raise ValueError at config validation time.
    for bad_overrides in (
        {"moe_tc_window_routing": False},
        {"moe_fused_gmm3d_gmm_combine": False},
        {"moe_dropless_fallback": "layer"},
        {"ragged_buffer_factor": 2.0},
        {"eval_interval": 10},
    ):
      with self.subTest(bad_overrides=bad_overrides):
        with self.assertRaises(ValueError):
          _make_config(True, "float32", False, **{**ep_overrides, **bad_overrides})

  def test_prequantized_fp8_weights_zero_copy_passthrough_and_grad_parity(self):
    """Pre-quantized FP8 `wi`/`wo` skip double-scaling, avoid FP8 grads, and match end-to-end via `fsdp_prefetch`."""
    k0, k1, k2, k3, kc = jax.random.split(jax.random.PRNGKey(2027), 5)
    num_tokens = 128
    dtype = jnp.bfloat16
    scale = 224.0 / float(jnp.finfo(jnp.float8_e4m3fn).max)
    x = jax.random.normal(k0, (num_tokens, _D), dtype)
    wi_bf16 = (0.5 * jax.random.normal(k1, (_E * _D, 2 * _F), jnp.float32)).astype(dtype)
    wo_bf16 = (0.5 * jax.random.normal(k2, (_E * _F, _D), jnp.float32)).astype(dtype)
    wi_fp8 = moe_fused_gmm3d.static_quantize(wi_bf16, jnp.float8_e4m3fn, scale)
    wo_fp8 = moe_fused_gmm3d.static_quantize(wo_bf16, jnp.float8_e4m3fn, scale)
    weights, sort_indices, group_sizes, _ = _random_routing(k3, num_tokens, _E, _K)
    cot = jax.random.normal(kc, (num_tokens, _D), jnp.float32)

    # 1) quantize_and_gather_weight skips static_quantize when w_local is already qtype (no double scaling).
    q_from_bf16 = moe_fused_gmm3d.quantize_and_gather_weight(wi_bf16, jnp.float8_e4m3fn, scale, (), (_E, _D, 2 * _F))
    q_from_fp8 = moe_fused_gmm3d.quantize_and_gather_weight(wi_fp8, jnp.float8_e4m3fn, scale, (), (_E, _D, 2 * _F))
    np.testing.assert_array_equal(np.asarray(q_from_fp8, np.float32), np.asarray(q_from_bf16, np.float32))
    # Sanity check: scaling twice (casting raw FP8 to bf16 and quantizing again) would differ.
    q_double = moe_fused_gmm3d.quantize_and_gather_weight(
        wi_fp8.astype(dtype), jnp.float8_e4m3fn, scale, (), (_E, _D, 2 * _F)
    )
    self.assertFalse(np.array_equal(np.asarray(q_double, np.float32), np.asarray(q_from_bf16, np.float32)))

    # 2) reduce_scatter_weight_grad & reduce_scatter_split_wi_grad never cast gradients to float8.
    dw_full = jax.random.normal(k1, (_E, _D, 2 * _F), dtype)
    rs_fp8 = moe_fused_gmm3d.reduce_scatter_weight_grad(dw_full, (), wi_fp8)
    rs_bf16 = moe_fused_gmm3d.reduce_scatter_weight_grad(dw_full, (), wi_bf16)
    self.assertEqual(rs_fp8.dtype, dtype)
    np.testing.assert_array_equal(np.asarray(rs_fp8, np.float32), np.asarray(rs_bf16, np.float32))
    rs_split_fp8 = moe_fused_gmm3d.reduce_scatter_split_wi_grad(dw_full[..., :_F], dw_full[..., _F:], (), wi_fp8)
    rs_split_bf16 = moe_fused_gmm3d.reduce_scatter_split_wi_grad(dw_full[..., :_F], dw_full[..., _F:], (), wi_bf16)
    self.assertEqual(rs_split_fp8.dtype, dtype)
    np.testing.assert_array_equal(np.asarray(rs_split_fp8, np.float32), np.asarray(rs_split_bf16, np.float32))

    # 3) End-to-end jax.value_and_grad parity on fused_moe_experts with pre-quantized FP8 weights.
    for split_dw in (True, False):
      with self.subTest(split_dw_gate=split_dw):
        params = moe_fused_gmm3d.FusedGmm3dParams(
            num_experts=_E,
            top_k=_K,
            emb_dim=_D,
            mlp_dim=_F,
            act_qtype=jnp.float8_e4m3fn,
            weight_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
            act_scale=scale,
            weight_scale=scale,
            compute_dtype=dtype,
            grad_dtype=dtype,
            split_dw_gate=split_dw,
            use_reference=True,
        )

        def loss_fn(x_, wi_, wo_, w_, p_=params):
          sorted_coeffs = w_.reshape(-1, 1)[sort_indices]
          y = moe_fused_gmm3d.fused_moe_experts(p_, x_, wi_, wo_, sorted_coeffs, sort_indices, group_sizes)
          return jnp.sum(y.astype(jnp.float32) * cot), y

        vg = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3), has_aux=True))
        (_, y_ref), (dx_ref, dwi_ref, dwo_ref, dw_ref) = vg(x, wi_bf16, wo_bf16, weights)
        (_, y_fp8), (dx_fp8, dwi_fp8, dwo_fp8, dw_fp8) = vg(x, wi_fp8, wo_fp8, weights)
        self.assertEqual(dwi_fp8.dtype, dtype)
        self.assertEqual(dwo_fp8.dtype, dtype)
        np.testing.assert_array_equal(np.asarray(y_fp8, np.float32), np.asarray(y_ref, np.float32))
        np.testing.assert_array_equal(np.asarray(dx_fp8, np.float32), np.asarray(dx_ref, np.float32))
        np.testing.assert_array_equal(np.asarray(dwi_fp8, np.float32), np.asarray(dwi_ref, np.float32))
        np.testing.assert_array_equal(np.asarray(dwo_fp8, np.float32), np.asarray(dwo_ref, np.float32))
        np.testing.assert_array_equal(np.asarray(dw_fp8, np.float32), np.asarray(dw_ref, np.float32))

    # 4) End-to-end RoutedMoE + fsdp_prefetch (prefetch_fsdp_fp8_weights=True) zero-copy FP8 passthrough.
    cfg_base = _make_config(
        True,
        "bfloat16",
        True,
        weight_dtype="float32",
        shard_mode="explicit",
        shard_embed_moe_on_fsdp=False,
        prefetch_fsdp_weights=True,
        prefetch_fsdp_fp8_weights=False,
        param_scan_axis=0,
        max_target_length=16,
    )
    mesh = Mesh(
        maxtext_utils.create_device_mesh(cfg_base),
        cfg_base.mesh_axes,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cfg_base.mesh_axes),
    )

    def build_stacked(cfg, n_layers):
      batch_size = int(cfg.per_device_batch_size) * jax.device_count()
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        layers = []
        for idx in range(n_layers):
          layer = moe.RoutedMoE(
              config=cfg,
              num_experts=cfg.num_experts,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=cfg.moe_mlp_dim,
              dtype=cfg.dtype,
              weight_dtype=cfg.weight_dtype,
              rngs=nnx.Rngs(params=idx),
          )
          dummy = jax.device_put(
              jnp.zeros((batch_size, cfg.max_target_length, _D), cfg.dtype),
              jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None)),
          )
          q_layer = qwix.quantize_model(layer, qwix.QtProvider(_fp8_rule(cfg)), dummy)
          nnx.pop(q_layer, nnx.Intermediate)
          layers.append(q_layer)
        gdef, _, _ = nnx.split(layers[0], nnx.Param, ...)
        stacked_p = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[nnx.state(l, nnx.Param) for l in layers])
        stacked_s = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[nnx.split(l, nnx.Param, ...)[2] for l in layers])
      return gdef, stacked_p, stacked_s

    def run_prefetch(cfg, gdef, p_tree, s_tree, x_in, cot_in, n_layers):
      def loss(p_, x_):
        y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
            nnx.merge(gdef, p_, s_tree), x_, length=n_layers, mesh=mesh, config=cfg
        )
        return jnp.sum(y.astype(jnp.float32) * cot_in), y

      def _shard_param(path, v):
        key = jax.tree_util.keystr(path)
        pspec = (
            jax.sharding.PartitionSpec(None, "fsdp", None)
            if ("'wi'" in key or "'wo'" in key)
            else jax.sharding.PartitionSpec()
        )
        return jax.device_put(v, jax.sharding.NamedSharding(mesh, pspec))

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        p_sh = jax.tree_util.tree_map_with_path(_shard_param, p_tree)
        x_sh = jax.device_put(x_in, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None, None)))
        vg = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
        lowered = vg.lower(p_sh, x_sh)
        hlo = lowered.as_text("hlo")
        (_, y), (gp, gx) = lowered.compile()(p_sh, x_sh)
      return np.asarray(y, np.float32), _state_dict(gp), np.asarray(gx, np.float32), hlo

    for weight_dtype, n_layers in (("float32", 6), ("bfloat16", 2)):
      with self.subTest(weight_dtype=weight_dtype):
        cfg_off = _make_config(
            True,
            "bfloat16",
            True,
            weight_dtype=weight_dtype,
            shard_mode="explicit",
            shard_embed_moe_on_fsdp=False,
            prefetch_fsdp_weights=True,
            prefetch_fsdp_fp8_weights=False,
            param_scan_axis=0,
            max_target_length=16,
        )
        cfg_on = _make_config(
            True,
            "bfloat16",
            True,
            weight_dtype=weight_dtype,
            shard_mode="explicit",
            shard_embed_moe_on_fsdp=False,
            prefetch_fsdp_weights=True,
            prefetch_fsdp_fp8_weights=True,
            param_scan_axis=0,
            max_target_length=16,
        )
        gdef_off, p_off, s_off = build_stacked(cfg_off, n_layers)
        gdef_on, p_on, s_on = build_stacked(cfg_on, n_layers)
        batch = int(cfg_off.per_device_batch_size) * jax.device_count()
        x_in = jax.random.normal(k0, (batch, cfg_off.max_target_length, _D), jnp.bfloat16)
        cot_in = jax.random.normal(kc, x_in.shape, jnp.float32)

        y_off, gp_off, gx_off, hlo_off = run_prefetch(cfg_off, gdef_off, p_off, s_off, x_in, cot_in, n_layers)
        y_on, gp_on, gx_on, hlo_on = run_prefetch(cfg_on, gdef_on, p_on, s_on, x_in, cot_in, n_layers)
        self.assertNotRegex(hlo_off, r"f8e4m3fn\[[^\]]+\].*all-gather")
        self.assertRegex(hlo_on, r"f8e4m3fn\[[^\]]+\].*all-gather")
        if n_layers >= 6:
          self.assertRegex(hlo_on, r"f8e4m3fn\[[^\]]+\][^\n]*\bwhile\(")
        # Outputs and gradients match closely (identical FP8 weight quantization scale) and preserve master dtypes.
        self.assertLess(_rel_err(y_on, y_off), 1e-2)
        self.assertLess(_rel_err(gx_on, gx_off), 1e-2)
        for k, v_off in gp_off.items():
          v_on = gp_on[k]
          self.assertEqual(v_on.dtype, v_off.dtype, f"dtype mismatch for {k}")
          self.assertNotEqual(v_on.dtype, jnp.float8_e4m3fn, f"unexpected fp8 grad for {k}")
          self.assertLess(_rel_err(v_on, v_off), 2e-2, f"grad mismatch for {k}")

  @_requires_lineage_kernels
  def test_ragged_quantize_and_absmax_pallas_interpret_full_tail_and_nan_padding(self):
    """Verifies `ragged_quantize` and `ragged_absmax_quantize` in interpret mode across full, tail, and NaN padding."""
    import os  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel
    from maxtext.experimental.lineage import ops as lineage_ops  # pylint: disable=import-outside-toplevel

    tpu_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    qtype = jnp.float8_e4m3fn
    fmax = float(jnp.finfo(qtype).max)
    rng = np.random.default_rng(42)
    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=tpu_info),
        mock.patch("jax._src.tpu_info.get_tpu_info", return_value=tpu_info),
    ):
      for shape in ((64, 128), (64, 2, 128)):
        base_np = rng.standard_normal(shape).astype(np.float32) * 3.5
        for num_tokens in (0, 32, 21):
          arr_np = base_np.copy()
          if num_tokens < shape[0]:
            arr_np[num_tokens:] = np.nan
            if num_tokens + 1 < shape[0]:
              arr_np[num_tokens + 1] = np.inf
          x = jnp.asarray(arr_np, dtype=jnp.bfloat16)
          scale_in = jnp.asarray([[0.25]], dtype=jnp.float32)

          q_stat = lineage_ops.ragged_quantize(x, scale_in, qtype, num_tokens, block_size_tokens=16, interpret=True)
          q_dyn, sc_dyn = lineage_ops.ragged_absmax_quantize(x, qtype, num_tokens, block_size_tokens=16, interpret=True)
          self.assertTrue(bool(jnp.all(jnp.isfinite(sc_dyn))))

          if num_tokens == 0:
            self.assertEqual(float(sc_dyn[0, 0]), 1.0)
            continue

          valid_f32 = x[:num_tokens].astype(jnp.float32)
          ref_stat = jnp.clip(valid_f32 * jnp.float32(1.0 / 0.25), -fmax, fmax).astype(qtype)
          amax = jnp.max(jnp.abs(valid_f32))
          ref_sc_f32 = jnp.where(amax > 0, amax / jnp.float32(fmax), jnp.float32(1.0))
          ref_inv_sc_f32 = jnp.float32(1.0) / ref_sc_f32
          ref_dyn = jnp.clip(valid_f32 * ref_inv_sc_f32, -fmax, fmax).astype(qtype)

          q_from_sc = lineage_ops.ragged_quantize(x, sc_dyn, qtype, num_tokens, block_size_tokens=16, interpret=True)
          np.testing.assert_array_equal(np.asarray(q_stat[:num_tokens], np.float32), np.asarray(ref_stat, np.float32))
          np.testing.assert_allclose(float(sc_dyn[0, 0]), float(ref_sc_f32), rtol=1e-6)
          np.testing.assert_array_equal(
              np.asarray(q_dyn[:num_tokens], np.float32),
              np.asarray(q_from_sc[:num_tokens], np.float32),
          )
          np.testing.assert_allclose(
              np.asarray(q_dyn[:num_tokens], np.float32), np.asarray(ref_dyn, np.float32), rtol=0.125, atol=1e-6
          )

          written_end = ((num_tokens + 15) // 16) * 16
          if num_tokens < written_end:
            tail_stat = np.asarray(q_stat[num_tokens:written_end], np.float32)
            tail_dyn = np.asarray(q_dyn[num_tokens:written_end], np.float32)
            self.assertTrue(np.all(tail_stat == 0.0))
            self.assertTrue(np.all(tail_dyn == 0.0))

      # Env override MPMD_RAGGED_QUANT_BLOCK selects requested block size cleanly.
      x2d = jnp.asarray(rng.standard_normal((64, 128)), dtype=jnp.bfloat16)
      with mock.patch.dict(os.environ, {"MPMD_RAGGED_QUANT_BLOCK": "32"}):
        q_env, sc_env = lineage_ops.ragged_absmax_quantize(x2d, qtype, 40, interpret=True)
      self.assertTrue(bool(jnp.all(jnp.isfinite(q_env[:64].astype(jnp.float32)))))
      self.assertTrue(bool(jnp.all(jnp.isfinite(sc_env))))

  @_requires_lineage_kernels
  def test_linear_combine_fwd_unique_destinations_parity_and_validation(self):
    """Verifies `linear_combine_fwd(..., unique_destinations=True)` matches standard mode and rejects `out != None`."""
    from unittest import mock  # pylint: disable=import-outside-toplevel
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel
    # pylint: disable-next=import-outside-toplevel
    from maxtext.experimental.lineage.gmmv2 import linear_combine_fwd as lcf

    rng = np.random.default_rng(123)
    num_experts, size_c, size_f, size_d, num_out_tokens = 4, 64, 128, 256, 80
    act = jnp.asarray(rng.standard_normal((size_c, size_f)), dtype=jnp.float8_e4m3fn)
    w_q = jnp.asarray(rng.standard_normal((num_experts, size_f, size_d)), dtype=jnp.float8_e4m3fn)
    group_sizes = jnp.asarray([16, 12, 20, 8], dtype=jnp.int32)  # active_rows = 56 <= 64
    active_rows = int(jnp.sum(group_sizes))
    # Distinct output token per active row, leaving 24 output tokens unvisited (must be zero-filled).
    chosen = rng.choice(num_out_tokens, size=active_rows, replace=False).astype(np.int32)
    padded_tok = np.zeros((size_c,), dtype=np.int32)
    padded_tok[:active_rows] = chosen
    sorted_tok = np.zeros((size_c,), dtype=np.int32)
    sorted_tok[:active_rows] = np.sort(chosen)
    token_indices = jnp.asarray(padded_tok, dtype=jnp.int32)
    sorted_tokens = jnp.asarray(sorted_tok, dtype=jnp.int32)
    out_scale = jnp.asarray([[0.125]], dtype=jnp.float32)
    tiles = lcf.Tiles(tile_m=32, tile_n=256, bucket_m=32, zero_window=32, zero_rows=32)
    interp = pltpu.InterpretParams()

    with self.assertRaisesRegex(ValueError, "unique_destinations=True requires out=None"):
      lcf.linear_combine_fwd(
          act,
          w_q,
          group_sizes,
          token_indices,
          0,
          sorted_tokens,
          out_scale=out_scale,
          num_out_tokens=num_out_tokens,
          out=jnp.zeros((num_out_tokens, size_d // 128, 128), dtype=jnp.bfloat16),
          tiles=tiles,
          unique_destinations=True,
          interpret=interp,
      )

    # 1) Unmocked TPU7x AOT lowering (including real sub-word relayout.store_2d_into_3d) for both modes.
    tpu7x = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")

    def _sds(a):
      return jax.ShapeDtypeStruct(a.shape, a.dtype)

    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((), (), abstract_device=tpu7x)):
      for uniq in (False, True):
        hlo_txt = (
            jax.jit(
                lambda a, w, gs, ti, st, s, u=uniq: lcf.linear_combine_fwd(
                    a, w, gs, ti, 0, st, out_scale=s, num_out_tokens=num_out_tokens, tiles=tiles, unique_destinations=u
                )
            )
            .trace(_sds(act), _sds(w_q), _sds(group_sizes), _sds(token_indices), _sds(sorted_tokens), _sds(out_scale))
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn("linear_combine_fwd", hlo_txt)

    # 2) Full Mosaic CPU interpret execution (replacing only sub-word Ref.bitcast store unsupported by mosaic/interpret).
    def _direct_store_2d_into_3d(ref, x2d, tm, row_start):
      n = x2d.shape[1] // 128
      ref[0:tm, row_start : row_start + n, :] = x2d.reshape(tm, n, 128)

    with mock.patch.object(lcf.relayout, "store_2d_into_3d", side_effect=_direct_store_2d_into_3d):
      y_std = lcf.linear_combine_fwd(
          act,
          w_q,
          group_sizes,
          token_indices,
          0,
          sorted_tokens,
          out_scale=out_scale,
          num_out_tokens=num_out_tokens,
          tiles=tiles,
          unique_destinations=False,
          interpret=interp,
      )
      y_uniq = lcf.linear_combine_fwd(
          act,
          w_q,
          group_sizes,
          token_indices,
          0,
          sorted_tokens,
          out_scale=out_scale,
          num_out_tokens=num_out_tokens,
          tiles=tiles,
          unique_destinations=True,
          interpret=interp,
      )
    np.testing.assert_array_equal(np.asarray(y_uniq, np.float32), np.asarray(y_std, np.float32))

    # Direct FP32 -> BF16 reference comparison across all visited and unvisited output tokens.
    ref = np.zeros((num_out_tokens, size_d), dtype=np.float32)
    off = 0
    act_f = np.asarray(act.astype(jnp.float32))
    w_f = np.asarray(w_q.astype(jnp.float32))
    for e, g in enumerate(np.asarray(group_sizes)):
      if g > 0:
        rows_bf16 = jnp.asarray((act_f[off : off + g] @ w_f[e]) * 0.125, dtype=jnp.bfloat16)
        ref[chosen[off : off + g]] = np.asarray(rows_bf16, dtype=np.float32)
        off += int(g)
    np.testing.assert_allclose(np.asarray(y_uniq, np.float32).reshape(num_out_tokens, size_d), ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
  absltest.main()
