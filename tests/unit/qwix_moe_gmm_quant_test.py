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

"""Tests for opt-in Qwix quantization of the MoE expert grouped matmuls (`qwix_quantize_moe_gmm`)."""

import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.m3 import models as m3_models
from maxtext.m3.configs import pyconfig_bridge
from maxtext.m3.infra import quantization as m3_quantization
from maxtext.utils import maxtext_utils
from tests.utils import test_helpers
import numpy as np
import pydantic
import qwix
import qwix.pallas as qpl

# (test name, quantization, dtype of the recipe's weights, activations and gradients).
_OPT_IN_RECIPES = (
    ("int4", "int4", jnp.int4),
    ("int8", "int8", jnp.int8),
    ("fp4", "fp4", jnp.float4_e2m1fn),
    ("fp8_e5m2", "fp8_e5m2", jnp.float8_e5m2),
    ("fp8", "fp8", jnp.float8_e4m3fn),
    ("fp8_e4m3", "fp8_e4m3", jnp.float8_e4m3fn),
)
# XLA:CPU cannot run the 4-bit recipes ("custom element sizes on non-sub-byte types"); qwix_moe_gmm_aot_google_test
# compiles them for TPU.
_CPU_RUNNABLE_RECIPES = tuple(recipe for recipe in _OPT_IN_RECIPES if recipe[0] not in ("int4", "fp4"))
_ERRORS = (ValueError, pydantic.ValidationError)


class _MoeLayer(nnx.Module):
  """Holds a `RoutedMoE` at `decoder/layers/moe`, where the decoder-layer Qwix rules match it."""

  def __init__(self, routed_moe: moe.RoutedMoE):
    self.moe = routed_moe

  def __call__(self, x):
    return self.moe(x)


class _MegabloxGmmLayer(nnx.Module):
  """Calls the megablox `ops.gmm` as `RoutedMoE` does, so the Qwix "gmm" rule reaches it by interception."""

  def __call__(self, lhs, rhs, group_sizes):
    return ops.gmm(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=jnp.dtype(jnp.float32),
        tiling=(128,) * 9,
        use_qwix_quantization=True,
        # RoutedMoE also interprets the Pallas TPU kernel when its mesh is not on TPU.
        interpret=True,
    )


class _GmmRuleLayer(nnx.Module):
  """Returns the Qwix rule that `ops.gmm` would see."""

  def __call__(self, x):
    del x
    return qpl.get_current_rule("gmm")


class _Decoder(nnx.Module):
  """Wraps `layer` at the `layers` attribute."""

  def __init__(self, layer: nnx.Module):
    self.layers = layer

  def __call__(self, *args):
    return self.layers(*args)


class _Model(nnx.Module):
  """Puts `layer` at `decoder/layers`."""

  def __init__(self, layer: nnx.Module):
    self.decoder = _Decoder(layer)

  def __call__(self, *args):
    return self.decoder(*args)


def _init_cfg(tmp_dir: str, *cli_overrides: str):
  """A small MoE config on CPU; later `key=value` overrides replace earlier ones and the defaults."""
  overrides = {
      "base_output_directory": tmp_dir,
      "enable_checkpointing": "false",
      "hardware": "cpu",
      "num_experts": "4",
      "num_experts_per_tok": "2",
      "base_emb_dim": "16",
      "base_mlp_dim": "16",
      "base_moe_mlp_dim": "16",
  }
  for override in cli_overrides:
    key, value = override.split("=", 1)
    overrides[key] = value
  return pyconfig.initialize(
      ["", test_helpers.get_test_config_path(), *(f"{key}={value}" for key, value in overrides.items())],
      run_name="qwix_moe_gmm_quant_test",
      skip_jax_distributed_system=True,
  )


def _quantized_matmuls(pairs, dtype) -> int:
  """Number of matmuls in a `m3_quantization.matmul_dtypes` count with both operands in `dtype`."""
  return pairs[(jnp.dtype(dtype), jnp.dtype(dtype))]


class QwixMoeGmmRuleAndConfigTest(parameterized.TestCase):
  """The Qwix rule `get_quantization_rule` builds, and the config validation of `qwix_quantize_moe_gmm`."""

  @parameterized.named_parameters(*_OPT_IN_RECIPES)
  def test_default_rule_covers_dot_general_only(self, recipe, dtype):
    cfg = _init_cfg(self.create_tempdir().full_path, f"quantization={recipe}", "use_qwix_quantization=true")
    self.assertFalse(cfg.qwix_quantize_moe_gmm)
    rule = quantizations.get_quantization_rule(cfg)[-1]
    self.assertEqual(tuple(rule.op_names), ("dot_general",))
    self.assertEqual((rule.weight_qtype, rule.act_qtype, rule.bwd_qtype), (dtype, dtype, dtype))

  @parameterized.named_parameters(*_OPT_IN_RECIPES)
  def test_opt_in_rule_adds_gmm_and_ragged_dot(self, recipe, dtype):
    cfg = _init_cfg(
        self.create_tempdir().full_path,
        f"quantization={recipe}",
        "use_qwix_quantization=true",
        "qwix_quantize_moe_gmm=true",
    )
    rule = quantizations.get_quantization_rule(cfg)[-1]
    self.assertEqual(tuple(rule.op_names), ("dot_general", "gmm", "ragged_dot"))
    self.assertEqual((rule.weight_qtype, rule.act_qtype, rule.bwd_qtype), (dtype, dtype, dtype))

  def test_fp4_e2m1_alias_follows_the_flag(self):
    fields = {"quantization": "fp4_e2m1", "quantize_router_proj": True, "qwix_bwd_weight_grad_tile_count": 1}
    rule_off = quantizations.get_quantization_rule(types.SimpleNamespace(qwix_quantize_moe_gmm=False, **fields))[-1]
    rule_on = quantizations.get_quantization_rule(types.SimpleNamespace(qwix_quantize_moe_gmm=True, **fields))[-1]
    self.assertEqual(tuple(rule_off.op_names), ("dot_general",))
    self.assertEqual(tuple(rule_on.op_names), ("dot_general", "gmm", "ragged_dot"))
    self.assertEqual(rule_on.weight_qtype, jnp.float4_e2m1fn)

  def test_requires_use_qwix_quantization(self):
    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True requires use_qwix_quantization=True"):
      _init_cfg(self.create_tempdir().full_path, "quantization=int8", "qwix_quantize_moe_gmm=true")

  def test_rejects_fp8_full_which_already_quantizes_gmm(self):
    with self.assertRaisesRegex(_ERRORS, r"does nothing with quantization='fp8_full': fp8_full already quantizes gmm"):
      _init_cfg(
          self.create_tempdir().full_path,
          "quantization=fp8_full",
          "use_qwix_quantization=true",
          "qwix_quantize_moe_gmm=true",
      )

  @parameterized.named_parameters(
      ("none", ""),
      ("multipass", "multipass", "qwix_multipass_mode=three_pass_fp8"),
      ("fp8_gpu", "fp8_gpu"),
      ("fp8_nanoo", "fp8_nanoo"),
      ("intmp", "intmp"),
      ("serve_fp8_weight", "serve_fp8_weight"),
  )
  def test_rejects_recipes_without_the_opt_in(self, quantization, *extra):
    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True requires quantization in"):
      _init_cfg(
          self.create_tempdir().full_path,
          f"quantization={quantization}",
          "use_qwix_quantization=true",
          "qwix_quantize_moe_gmm=true",
          *extra,
      )

  @parameterized.named_parameters(
      ("dense_model", ("num_experts=1", "num_experts_per_tok=1", "base_moe_mlp_dim=-1"), r"num_experts=1"),
      ("dense_moe_einsum", ("sparse_matmul=false",), r"sparse_matmul=False"),
      ("tokamax_gmm_v1", ("hardware=tpu", "use_tokamax_gmm=true"), r"use_tokamax_gmm=True"),
      (
          "tokamax_gmm_v2",
          ("hardware=tpu", "use_tokamax_gmm=true", "use_gmm_v2=true"),
          r"use_tokamax_gmm=True, use_gmm_v2=True",
      ),
      ("te_moe_block", ("te_moe_block=true",), r"te_moe_block=True"),
      ("te_grouped_gemm", ("use_te_grouped_gemm=true",), r"use_te_grouped_gemm=True"),
      ("fused_gmm3d", ("moe_use_fused_gmm3d=true",), r"moe_use_fused_gmm3d=True"),
      ("batch_split", ("use_batch_split_schedule=true",), r"use_batch_split_schedule=True"),
      ("fp8_moe_fake_quant", ("fp8_moe_fake_quant=true",), r"fp8_moe_fake_quant=True, moe_fake_quant_dtype='fp8'"),
      (
          "moe_fake_quant_dtype_fp8",
          ("moe_fake_quant_dtype=fp8",),
          r"fp8_moe_fake_quant=True, moe_fake_quant_dtype='fp8'",
      ),
      ("moe_fake_quant_dtype_fp4", ("moe_fake_quant_dtype=fp4",), r"moe_fake_quant_dtype='fp4'"),
      ("vllm_rpa", ("attention=vllm_rpa",), r"attention='vllm_rpa'"),
  )
  def test_rejects_moe_paths_the_flag_does_not_reach(self, overrides, message):
    with self.assertRaisesRegex(_ERRORS, rf"qwix_quantize_moe_gmm=True does not support .*{message}"):
      _init_cfg(
          self.create_tempdir().full_path,
          "quantization=int8",
          "use_qwix_quantization=true",
          "qwix_quantize_moe_gmm=true",
          *overrides,
      )

  def test_rl_config_validates_the_flag(self):
    def rl_config(**overrides):
      fields = {"run_name": "rl", "model_name": "qwen3-4b", "quantization": "int8", "num_experts": 4}
      return config_types.RLConfig.model_validate({**fields, "qwix_quantize_moe_gmm": True, **overrides})

    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True requires use_qwix_quantization=True"):
      rl_config()
    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True does not support sparse_matmul=False"):
      rl_config(use_qwix_quantization=True, sparse_matmul=False)
    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True does not support use_gmm_v2=True"):
      rl_config(use_qwix_quantization=True, use_gmm_v2=True)
    with self.assertRaisesRegex(
        _ERRORS, r"qwix_quantize_moe_gmm=True does not support fp8_moe_fake_quant=True, moe_fake_quant_dtype='fp8'"
    ):
      rl_config(use_qwix_quantization=True, fp8_moe_fake_quant=True)
    with self.assertRaisesRegex(
        _ERRORS, r"qwix_quantize_moe_gmm=True does not support fp8_moe_fake_quant=True, moe_fake_quant_dtype='fp8'"
    ):
      rl_config(use_qwix_quantization=True, moe_fake_quant_dtype="fp8")
    with self.assertRaisesRegex(_ERRORS, r"qwix_quantize_moe_gmm=True does not support moe_fake_quant_dtype='fp4'"):
      rl_config(use_qwix_quantization=True, moe_fake_quant_dtype="fp4")
    with self.assertRaisesRegex(_ERRORS, r"fp8_moe_fake_quant=True conflicts with moe_fake_quant_dtype='fp4'"):
      rl_config(use_qwix_quantization=True, fp8_moe_fake_quant=True, moe_fake_quant_dtype="fp4")
    self.assertTrue(
        rl_config(use_qwix_quantization=True, fp8_moe_fake_quant=False, moe_fake_quant_dtype="bf16").qwix_quantize_moe_gmm
    )

  def test_m3_rejects_the_flag(self):
    self.assertEqual(
        m3_quantization.unsupported_settings(types.SimpleNamespace(qwix_quantize_moe_gmm=True)),
        {"qwix_quantize_moe_gmm": True},
    )
    moe_cfg = types.SimpleNamespace(
        model_name="glm5.3-flash",
        num_experts=4,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        qwix_quantize_moe_gmm=True,
    )
    with self.assertRaisesRegex(ValueError, r"m3 MoE does not support .*qwix_quantize_moe_gmm.*True"):
      m3_models.validate_model_moe_config(moe_cfg)
    moe_cfg.qwix_quantize_moe_gmm = False
    m3_models.validate_model_moe_config(moe_cfg)

    # Custom-YAML `qwix_quantize_moe_gmm: true` (absent from `model_fields_set`) is rejected by `from_pyconfig`.
    yaml_cfg = types.SimpleNamespace(
        model_name="glm5.3-flash",
        model_fields_set=set(),
        opt_type="adamw",
        qwix_quantize_moe_gmm=True,
    )
    with self.assertRaisesRegex(pyconfig_bridge.ConfigMigrationError, r"qwix_quantize_moe_gmm=True"):
      pyconfig_bridge.from_pyconfig(yaml_cfg)

    tmp_dir = self.create_tempdir().full_path
    cli_on = pyconfig.initialize(
        [
            "",
            test_helpers.get_test_config_path(),
            f"base_output_directory={tmp_dir}",
            "model_name=qwen3-30b-a3b",
            "megablox=false",
            "quantization=int8",
            "use_qwix_quantization=true",
            "qwix_quantize_moe_gmm=true",
        ],
        run_name="qwix_moe_gmm_quant_test",
        skip_jax_distributed_system=True,
    )
    with self.assertRaisesRegex(pyconfig_bridge.ConfigMigrationError, r"qwix_quantize_moe_gmm=True"):
      pyconfig_bridge.from_pyconfig(cli_on)

    # Explicit inactive CLI `qwix_quantize_moe_gmm=false` is accepted by `from_pyconfig`.
    cli_off = pyconfig.initialize(
        [
            "",
            test_helpers.get_test_config_path(),
            f"base_output_directory={tmp_dir}",
            "model_name=qwen3-0.6b",
            "qwix_quantize_moe_gmm=false",
        ],
        run_name="qwix_moe_gmm_quant_test",
        skip_jax_distributed_system=True,
    )
    self.assertIn("qwix_quantize_moe_gmm", cli_off._pydantic_config.model_fields_set)  # pylint: disable=protected-access
    pyconfig_bridge.from_pyconfig(cli_off)


class QwixMoeGmmRoutedMoeTest(parameterized.TestCase):
  """A tiny `RoutedMoE` on the `jax.lax.ragged_dot` path (hardware=cpu), on 4 CPU devices."""

  def _cfg(self, recipe, opt_in):
    """Returns a small CPU MoE config with `qwix_quantize_moe_gmm` set to `opt_in`."""
    return _init_cfg(
        self.create_tempdir().full_path,
        f"quantization={recipe}",
        "use_qwix_quantization=true",
        f"qwix_quantize_moe_gmm={opt_in}",
        "quantize_router_proj=false",
        "dtype=float32",
        "weight_dtype=float32",
        "scan_layers=false",
        "per_device_batch_size=1",
        "max_target_length=4",
    )

  def _quantized_moe(self, cfg, mesh):
    """Builds and quantizes a single-layer `RoutedMoE` model for `cfg`."""
    routed_moe = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        weight_dtype=jnp.dtype(jnp.float32),
        dtype=jnp.dtype(jnp.float32),
        rngs=nnx.Rngs(params=0),
    )
    return quantizations.maybe_quantize_model(_Model(_MoeLayer(routed_moe)), cfg)

  @parameterized.named_parameters(*_OPT_IN_RECIPES)
  def test_gmm_rule_follows_the_flag(self, recipe, dtype):
    x = jnp.ones((2, 4), dtype=jnp.float32)
    self.assertIsNone(quantizations.maybe_quantize_model(_Model(_GmmRuleLayer()), self._cfg(recipe, "false"))(x))
    rule = quantizations.maybe_quantize_model(_Model(_GmmRuleLayer()), self._cfg(recipe, "true"))(x)
    self.assertIsInstance(rule, qwix.QtRule)
    self.assertEqual((rule.weight_qtype, rule.act_qtype, rule.bwd_qtype), (dtype, dtype, dtype))

  @parameterized.named_parameters(*_OPT_IN_RECIPES)
  def test_expert_matmuls_are_quantized_in_forward_and_backward(self, recipe, dtype):
    cfg_off, cfg_on = self._cfg(recipe, "false"), self._cfg(recipe, "true")
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg_off), cfg_off.mesh_axes)
    x = jax.random.normal(jax.random.key(0), (jax.device_count(), 4, 16), jnp.float32)

    def forward(model):
      return model(x)[0]

    def loss_and_grad(model):
      return nnx.value_and_grad(lambda m: jnp.sum(m(x)[0] ** 2))(model)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_off.logical_axis_rules):
      models = {"off": self._quantized_moe(cfg_off, mesh), "on": self._quantized_moe(cfg_on, mesh)}
      counts = {}
      for opt_in, model in models.items():
        counts[("forward", opt_in)] = _quantized_matmuls(m3_quantization.matmul_dtypes(forward, model), dtype)
        counts[("grad", opt_in)] = _quantized_matmuls(m3_quantization.matmul_dtypes(loss_and_grad, model), dtype)

    # wi_0, wi_1 and wo: three grouped matmuls forward, each adding an activation- and a weight-gradient one.
    self.assertEqual(counts, {("forward", "off"): 0, ("grad", "off"): 0, ("forward", "on"): 3, ("grad", "on"): 9})

  @parameterized.named_parameters(*_CPU_RUNNABLE_RECIPES)
  def test_forward_and_backward_step_runs_and_changes_numerics(self, recipe, dtype):
    del dtype
    cfg_off, cfg_on = self._cfg(recipe, "false"), self._cfg(recipe, "true")
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg_off), cfg_off.mesh_axes)
    x = jax.random.normal(jax.random.key(3), (jax.device_count(), 4, 16), jnp.float32)

    @nnx.jit
    def step(model):
      def loss_fn(m):
        out, _, _ = m(x)
        return jnp.sum(out * out), out

      (_, out), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
      return out, grads

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_off.logical_axis_rules):
      out_off, grads_off = step(self._quantized_moe(cfg_off, mesh))
      out_on, grads_on = step(self._quantized_moe(cfg_on, mesh))

    self.assertTrue(np.all(np.isfinite(np.asarray(out_on))))
    self.assertGreater(float(jnp.max(jnp.abs(out_on - out_off))), 1e-4)
    for name in ("wi_0", "wi_1", "wo"):
      g_on = np.asarray(getattr(grads_on.decoder.layers.moe, name).get_value())
      g_off = np.asarray(getattr(grads_off.decoder.layers.moe, name).get_value())
      self.assertTrue(np.all(np.isfinite(g_on)), name)
      self.assertGreater(float(np.max(np.abs(g_on - g_off))), 1e-6, name)


class QwixMoeGmmMegabloxTest(parameterized.TestCase):
  """The megablox `ops.gmm` (the default TPU MoE kernel) under the rule the flag adds, interpreted on CPU."""

  def _value_and_grads(self, gmm_fn):
    """Runs `gmm_fn` and returns its output and `(dlhs, drhs)` gradients."""
    lhs = jax.random.normal(jax.random.key(0), (256, 128), jnp.float32)
    rhs = jax.random.normal(jax.random.key(1), (4, 128, 128), jnp.float32)
    cotangent = jax.random.normal(jax.random.key(2), (256, 128), jnp.float32)
    group_sizes = jnp.array((64, 32, 96, 64), jnp.int32)

    def loss(lhs, rhs):
      out = gmm_fn(lhs, rhs, group_sizes)
      return jnp.sum(out * cotangent), out

    (_, out), (dlhs, drhs) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(lhs, rhs)
    return out, dlhs, drhs

  @parameterized.named_parameters(*_CPU_RUNNABLE_RECIPES)
  def test_megablox_gmm_quantizes_like_qwix_ragged_dot_qt(self, recipe, dtype):
    tmp_dir = self.create_tempdir().full_path
    cfg_on = _init_cfg(tmp_dir, f"quantization={recipe}", "use_qwix_quantization=true", "qwix_quantize_moe_gmm=true")
    cfg_off = _init_cfg(tmp_dir, f"quantization={recipe}", "use_qwix_quantization=true")
    # What qwix.QtProvider runs for an intercepted jax.lax.ragged_dot under the same rule.
    qt_config = qwix.RaggedDotQtConfig(lhs_qtype=dtype, rhs_qtype=dtype, dlhs_grad_qtype=dtype, drhs_grad_qtype=dtype)

    gmm_on = self._value_and_grads(quantizations.maybe_quantize_model(_Model(_MegabloxGmmLayer()), cfg_on))
    gmm_off = self._value_and_grads(quantizations.maybe_quantize_model(_Model(_MegabloxGmmLayer()), cfg_off))
    qwix_ref = self._value_and_grads(
        lambda l, r, gs: qwix.ragged_dot_qt(l, r, gs, qt_config, preferred_element_type=jnp.float32)
    )
    fp_ref = self._value_and_grads(lambda l, r, gs: jax.lax.ragged_dot(l, r, gs, preferred_element_type=jnp.float32))

    for name, on, off, ref, fp in zip(("out", "dlhs", "drhs"), gmm_on, gmm_off, qwix_ref, fp_ref, strict=True):
      # Opted in, the forward, activation-gradient and weight-gradient GMMs all quantize as qwix.ragged_dot_qt does.
      np.testing.assert_allclose(on, ref, rtol=1e-3, atol=1e-3 * float(jnp.max(jnp.abs(ref))), err_msg=name)
      self.assertGreater(float(jnp.max(jnp.abs(on - fp))), 1e-3 * float(jnp.max(jnp.abs(fp))), msg=name)
      # By default the megablox GMM stays in full precision.
      np.testing.assert_allclose(off, fp, rtol=1e-5, atol=1e-5, err_msg=name)


if __name__ == "__main__":
  absltest.main()
