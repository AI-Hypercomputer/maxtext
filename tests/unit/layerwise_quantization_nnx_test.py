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

"""Unit tests for the NNX path of layerwise_quantization.

Covers `_strip_kernels_at_quantized_paths` — the convert→serve shape converter
that drops the redundant full-precision kernel from quantized DenseGeneral
nodes while leaving non-quantized kernels (norms, embeddings) intact.
"""

import os
import sys
import tempfile

from absl.testing import absltest
from flax import nnx
from flax.core.meta import Partitioned
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext.common import common_types
from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import moe as moe_lib
from maxtext.layers import quantizations
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from maxtext.utils.layerwise_quantization import LayerwiseQuantization
import numpy as np
import orbax.checkpoint as ocp


class StripKernelsTest(absltest.TestCase):

  def test_drops_kernel_at_quantized_dense(self):
    """A node with both `kernel` and `AqtDotGeneral_0` loses the kernel."""
    state = {
        "decoder": {
            "layers": {
                "mlp": {
                    "wi": {
                        "kernel": "FULL_PRECISION_W",
                        "AqtDotGeneral_0": {"qrhs": {"frozen": "AQT_STATE"}},
                    }
                }
            }
        }
    }
    out = LayerwiseQuantization._strip_kernels_at_quantized_paths(state)  # pylint: disable=protected-access
    wi = out["decoder"]["layers"]["mlp"]["wi"]
    self.assertNotIn("kernel", wi)
    self.assertIn("AqtDotGeneral_0", wi)
    self.assertEqual(wi["AqtDotGeneral_0"]["qrhs"]["frozen"], "AQT_STATE")

  def test_preserves_non_quantized_kernel(self):
    """A non-quantized kernel (e.g. embedding, norm) survives."""
    state = {
        "decoder": {
            "decoder_norm": {"scale": "NORM_SCALE"},
            "logits_dense": {"kernel": "LOGITS_KERNEL"},  # no AqtDotGeneral_0 sibling
        },
        "token_embedder": {"embedding": "EMB"},
    }
    out = LayerwiseQuantization._strip_kernels_at_quantized_paths(state)  # pylint: disable=protected-access
    self.assertEqual(out["decoder"]["logits_dense"]["kernel"], "LOGITS_KERNEL")
    self.assertEqual(out["decoder"]["decoder_norm"]["scale"], "NORM_SCALE")
    self.assertEqual(out["token_embedder"]["embedding"], "EMB")

  def test_mixed_tree(self):
    """Quantized + non-quantized at the same depth: only the quantized one strips."""
    state = {
        "self_attention": {
            "qkv_proj": {"kernel": "QKV", "AqtDotGeneral_0": "AQT"},
            "out": {"kernel": "OUT_FULL"},  # non-quantized output projection
        }
    }
    out = LayerwiseQuantization._strip_kernels_at_quantized_paths(state)  # pylint: disable=protected-access
    self.assertNotIn("kernel", out["self_attention"]["qkv_proj"])
    self.assertEqual(out["self_attention"]["out"]["kernel"], "OUT_FULL")

  def test_strips_routed_moe_weights_with_quant_einsum(self):
    """RoutedMoE weights with sibling quant_einsum_* wrappers are stripped."""
    state = {
        "MoeBlock_0": {
            "wi_0": "W0",
            "wi_1": "W1",
            "wo": "WO",
            "quant_einsum_wi_0": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QT0"}}},
            "quant_einsum_wi_1": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QT1"}}},
            "quant_einsum_wo": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QTO"}}},
            "gate": {"kernel": "GATE_K"},
        }
    }
    out = LayerwiseQuantization._strip_kernels_at_quantized_paths(state)  # pylint: disable=protected-access
    moe = out["MoeBlock_0"]
    self.assertNotIn("wi_0", moe)
    self.assertNotIn("wi_1", moe)
    self.assertNotIn("wo", moe)
    self.assertIn("quant_einsum_wi_0", moe)
    self.assertIn("quant_einsum_wi_1", moe)
    self.assertIn("quant_einsum_wo", moe)
    self.assertEqual(moe["gate"]["kernel"], "GATE_K")

  def test_strips_prefused_moe_wi_and_preserves_empty_quant_einsum(self):
    """Prefused `wi` strips only when sibling quant_einsum_wi_{0,1} hold AQT state."""
    state = {
        "prefused_quant": {
            "wi": "FUSED_WI",
            "wo": "WO",
            "quant_einsum_wi_0": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QT0"}}},
            "quant_einsum_wi_1": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QT1"}}},
            "quant_einsum_wo": {"AqtDotGeneral_0": {"qrhs": {"frozen": "QTO"}}},
        },
        "unquantized_empty_wrapper": {
            "wi_0": "KEEP_W0",
            "quant_einsum_wi_0": {},
        },
    }
    out = LayerwiseQuantization._strip_kernels_at_quantized_paths(state)  # pylint: disable=protected-access
    self.assertNotIn("wi", out["prefused_quant"])
    self.assertNotIn("wo", out["prefused_quant"])
    self.assertEqual(out["unquantized_empty_wrapper"]["wi_0"], "KEEP_W0")


def _unbox(x):
  return x.value if isinstance(x, Partitioned) else x


def _wrap_value(node):
  if isinstance(node, dict):
    return {k: _wrap_value(v) for k, v in node.items()}
  return {"value": node}


def _dequant_qtensor(qt):
  qvalue = np.asarray(_unbox(qt.qvalue), dtype=np.float32)
  scale = np.asarray(_unbox(qt.scale[0]), dtype=np.float32)
  return qvalue * scale


class DeepSeekLayerwiseQuantizationTest(absltest.TestCase):
  """End-to-end NNX convert tests for DeepSeek hybrid Dense + RoutedMoE."""

  def _init_cfg(
      self,
      *,
      model_name: str = "deepseek2-16b",
      scan_layers: bool = False,
      routed_bias: bool = False,
      load_ckpt_path: str | None = None,
      save_quant_ckpt_path: str | None = None,
      checkpoint_is_quantized: bool = False,
  ):
    """Builds a minimal DeepSeek config for fast CPU convert/serve tests."""
    base_yml = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")
    args = [
        sys.argv[0],
        base_yml,
        f"model_name={model_name}",
        "override_model_config=true",
        "base_emb_dim=8",
        "base_num_query_heads=4",
        "base_num_kv_heads=4",
        "base_mlp_dim=16",
        "base_moe_mlp_dim=8",
        "base_num_decoder_layers=2",
        "first_num_dense_layers=1",
        "num_experts=4",
        "num_experts_per_tok=2",
        "shared_experts=1",
        "n_routing_groups=1",
        "topk_routing_group=1",
        "q_lora_rank=0",
        "kv_lora_rank=4",
        "qk_nope_head_dim=4",
        "qk_rope_head_dim=4",
        "v_head_dim=4",
        "vocab_size=32",
        "ici_fsdp_parallelism=1",
        "ici_autoregressive_parallelism=1",
        "ici_tensor_parallelism=-1",
        "attention=dot_product",
        "max_target_length=4",
        "max_prefill_predict_length=4",
        "per_device_batch_size=1",
        f"scan_layers={str(scan_layers).lower()}",
        f"routed_bias={str(routed_bias).lower()}",
        "quantization=int8",
        "sparse_matmul=false",
        "checkpoint_storage_use_ocdbt=false",
        "checkpoint_storage_use_zarr3=false",
        "skip_jax_distributed_system=true",
    ]
    if load_ckpt_path is not None:
      args += [
          f"load_parameters_path={load_ckpt_path}",
          f"checkpoint_is_quantized={str(checkpoint_is_quantized).lower()}",
          "enable_checkpointing=true",
      ]
    else:
      args += ["enable_checkpointing=false"]
    if save_quant_ckpt_path is not None:
      args += [f"save_quantized_params_path={save_quant_ckpt_path}"]
    return pyconfig.initialize(args)

  def _assert_copy_and_convert(self, *, scan_layers: bool, routed_bias: bool = False):
    """Copies weights into a convert model, runs forward, and checks AQT/serve state."""
    model_name = "deepseek3-671b" if routed_bias else "deepseek2-16b"
    cfg = self._init_cfg(model_name=model_name, scan_layers=scan_layers, routed_bias=routed_bias)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with mesh, logical_axis_rules(cfg.logical_axis_rules):
      train_model = model_creation_utils.from_config(
          cfg,
          mesh=mesh,
          rngs=maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.PRNGKey(0)),
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="train",
      )
      convert_model = model_creation_utils.from_config(
          cfg,
          mesh=mesh,
          rngs=maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.PRNGKey(1)),
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="convert",
      )

    moe_prefix = ("decoder", "moe_layers" if scan_layers else "moe_layers_0", "DeepSeekMoeBlock_0", "MoeBlock_0")
    if routed_bias:
      # Default bias init is all-zeros on both models; set non-zero values on train_model
      # so asserting equality after _copy_kernel_leaves_ genuinely proves MoEBiasVar was copied.
      bias_state = nnx.state(train_model, moe_lib.MoEBiasVar)
      bias_flat = dict(bias_state.flat_state())
      gate_bias_path = moe_prefix + ("gate", "bias")
      self.assertIn(gate_bias_path, bias_flat)
      orig_bias = bias_flat[gate_bias_path].get_value()
      bias_flat[gate_bias_path].set_value(
          jnp.broadcast_to(jnp.linspace(0.1, 0.4, cfg.num_experts, dtype=orig_bias.dtype), orig_bias.shape)
      )
      nnx.update(train_model, bias_state)

    # Record initial random convert weights before copying to prove AQT calibration uses source weights.
    weight_filter = (nnx.Param, moe_lib.MoEBiasVar)
    src_params = dict(nnx.state(train_model, weight_filter).flat_state())
    pre_copy_dst_params = {
        path: np.asarray(var[...]).copy() for path, var in nnx.state(convert_model, weight_filter).flat_state()
    }

    LayerwiseQuantization._copy_kernel_leaves_(convert_model, train_model)  # pylint: disable=protected-access

    dst_params = dict(nnx.state(convert_model, weight_filter).flat_state())
    self.assertEqual(set(src_params.keys()), set(dst_params.keys()))
    for path, src_var in src_params.items():
      np.testing.assert_array_equal(
          np.asarray(dst_params[path][...]),
          np.asarray(src_var[...]),
          err_msg=f"Weight mismatch at {path}",
      )

    # Verify routed expert weights (wi_0, wi_1, wo), shared expert kernels, router kernel, and dense kernel.
    for w_name in ("wi_0", "wi_1", "wo"):
      self.assertIn(moe_prefix + (w_name,), dst_params)
    self.assertIn(moe_prefix + ("gate", "kernel"), dst_params)
    if routed_bias:
      self.assertIn(moe_prefix + ("gate", "bias"), dst_params)
    shared_prefix = (
        "decoder",
        "moe_layers" if scan_layers else "moe_layers_0",
        "DeepSeekMoeBlock_0",
        "shared_experts",
        "wi_0",
        "kernel",
    )
    self.assertIn(shared_prefix, dst_params)

    L = cfg.max_target_length
    tokens = jnp.zeros((1, L), dtype=jnp.int32)
    pos = jnp.arange(L, dtype=jnp.int32)[None, :]
    seg = jnp.ones((1, L), dtype=jnp.int32)
    with mesh, logical_axis_rules(cfg.logical_axis_rules):
      # Also verify TRAIN-mode forward succeeds without GraphDef growth on nnx.update.
      train_logits = train_model(
          tokens,
          pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
          model_mode=common_types.MODEL_MODE_TRAIN,
      )
      self.assertTrue(bool(jnp.all(jnp.isfinite(train_logits))))
      convert_logits = convert_model(
          tokens,
          pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
          model_mode=common_types.MODEL_MODE_TRAIN,
      )

    # Verify quant_einsum_{wi_0, wi_1, wo} qrhs.frozen exist and approximate source weights (not random init).
    convert_full_state = nnx.state(convert_model)
    convert_flat = dict(convert_full_state.flat_state())
    for w_name in ("wi_0", "wi_1", "wo"):
      q_path = moe_prefix + (f"quant_einsum_{w_name}", "AqtDotGeneral_0", "qrhs", "frozen")
      self.assertIn(q_path, convert_flat, f"Missing AQT frozen state at {q_path}")
      qt = convert_flat[q_path].get_value()
      dequant = _dequant_qtensor(qt)
      src_w = np.asarray(src_params[moe_prefix + (w_name,)][...], dtype=np.float32)
      rand_w = pre_copy_dst_params[moe_prefix + (w_name,)].astype(np.float32)
      if scan_layers:
        src_w = np.moveaxis(src_w, cfg.param_scan_axis, 0)
        rand_w = np.moveaxis(rand_w, cfg.param_scan_axis, 0)
      self.assertEqual(dequant.shape, src_w.shape)
      self.assertLess(np.max(np.abs(dequant - src_w)), 0.05, f"AQT {w_name} does not match source weights")
      self.assertGreater(np.max(np.abs(dequant - rand_w)), 0.05, f"AQT {w_name} still reflects random init")

    convert_pure = convert_full_state.filter(
        lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat))
    ).to_pure_dict()
    serve_state = LayerwiseQuantization._strip_kernels_at_quantized_paths(convert_pure)  # pylint: disable=protected-access
    moe_dict = serve_state["decoder"]["moe_layers" if scan_layers else "moe_layers_0"]["DeepSeekMoeBlock_0"]["MoeBlock_0"]
    for w_name in ("wi_0", "wi_1", "wo"):
      self.assertNotIn(w_name, moe_dict)
      self.assertIn(f"quant_einsum_{w_name}", moe_dict)
    return cfg, mesh, convert_model, serve_state, convert_logits

  def test_copy_and_convert_forward_deepseek_unscanned(self):
    """Verifies weight copy, convert forward, and kernel stripping with scan_layers=False."""
    self._assert_copy_and_convert(scan_layers=False, routed_bias=True)

  def test_copy_and_convert_forward_deepseek_scanned(self):
    """Verifies weight copy, convert forward, and kernel stripping with scan_layers=True."""
    self._assert_copy_and_convert(scan_layers=True, routed_bias=True)

  def test_deepseek_serve_roundtrip(self):
    """Runs LayerwiseQuantization.load_and_quantize() end-to-end and reloads in SERVE mode."""
    cfg_init = self._init_cfg(scan_layers=False)
    mesh = maxtext_utils.get_mesh_from_config(cfg_init)
    with mesh, logical_axis_rules(cfg_init.logical_axis_rules):
      fp_model = model_creation_utils.from_config(
          cfg_init,
          mesh=mesh,
          rngs=maxtext_utils_nnx.create_nnx_rngs(cfg_init, rng_key=jax.random.PRNGKey(0)),
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="train",
      )
      ref_convert_model = model_creation_utils.from_config(
          cfg_init,
          mesh=mesh,
          rngs=maxtext_utils_nnx.create_nnx_rngs(cfg_init, rng_key=jax.random.PRNGKey(1)),
          model_mode=common_types.MODEL_MODE_TRAIN,
          quant_mode_str="convert",
      )
    LayerwiseQuantization._copy_kernel_leaves_(ref_convert_model, fp_model)  # pylint: disable=protected-access

    L = cfg_init.max_target_length
    tokens = jnp.zeros((1, L), dtype=jnp.int32)
    pos = jnp.arange(L, dtype=jnp.int32)[None, :]
    seg = jnp.ones((1, L), dtype=jnp.int32)
    with mesh, logical_axis_rules(cfg_init.logical_axis_rules):
      expected_logits = ref_convert_model(
          tokens,
          pos,
          decoder_segment_ids=seg,
          enable_dropout=False,
          model_mode=common_types.MODEL_MODE_TRAIN,
      )

    fp_pure = (
        nnx.state(fp_model)
        .filter(lambda path, var: not isinstance(var, (nnx.RngState, nnx.Cache, nnx.Intermediate, nnx.BatchStat)))
        .to_pure_dict()
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    fp_pure = jax.tree.map(
        lambda x: jax.device_put(x, replicated) if isinstance(x, jax.Array) else x,
        fp_pure,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      fp_ckpt_path = os.path.join(tmpdir, "deepseek_fp_ckpt")
      quant_ckpt_path = os.path.join(tmpdir, "deepseek_quant_ckpt")
      orbax_checkpointer = ocp.PyTreeCheckpointer(use_ocdbt=False, use_zarr3=False)
      orbax_checkpointer.save(fp_ckpt_path, _wrap_value(fp_pure), force=True)

      # Run the production LayerwiseQuantization.load_and_quantize() entrypoint end-to-end.
      cfg_quant = self._init_cfg(
          scan_layers=False,
          load_ckpt_path=fp_ckpt_path,
          save_quant_ckpt_path=quant_ckpt_path,
          checkpoint_is_quantized=False,
      )
      LayerwiseQuantization(cfg_quant, jax.random.PRNGKey(42)).load_and_quantize()

      cfg_load = self._init_cfg(
          scan_layers=False,
          load_ckpt_path=quant_ckpt_path,
          checkpoint_is_quantized=True,
      )
      with mesh, logical_axis_rules(cfg_load.logical_axis_rules):
        loaded_model = model_creation_utils.from_pretrained(
            cfg_load,
            mesh=mesh,
            model_mode=common_types.MODEL_MODE_TRAIN,
            rng_key=jax.random.PRNGKey(1),
            quant_mode_str="serve",
        )

      expected_qrhs = {
          path: _unbox(var.get_value().qvalue)
          for path, var in nnx.state(ref_convert_model).flat_state()
          if len(path) >= 2 and path[-2:] == ("qrhs", "frozen")
      }
      loaded_flat = dict(nnx.state(loaded_model).flat_state())
      loaded_qrhs = {
          path: _unbox(var.get_value().qvalue)
          for path, var in loaded_flat.items()
          if len(path) >= 2 and path[-2:] == ("qrhs", "frozen")
      }
      self.assertEqual(set(expected_qrhs.keys()), set(loaded_qrhs.keys()))
      for path, expected_qv in expected_qrhs.items():
        self.assertTrue(
            jnp.array_equal(loaded_qrhs[path].astype(jnp.int32), expected_qv.astype(jnp.int32)),
            f"qvalue not preserved at {path}",
        )

      # Full-precision routed-expert weights must not exist in SERVE-mode state.
      moe_prefix = ("decoder", "moe_layers_0", "DeepSeekMoeBlock_0", "MoeBlock_0")
      for w_name in ("wi_0", "wi_1", "wo"):
        self.assertNotIn(moe_prefix + (w_name,), loaded_flat)

      # Verify the reloaded SERVE-mode model produces matching finite logits without full-precision MoE weights.
      with mesh, logical_axis_rules(cfg_load.logical_axis_rules):
        serve_logits = loaded_model(
            tokens,
            pos,
            decoder_segment_ids=seg,
            enable_dropout=False,
            model_mode=common_types.MODEL_MODE_TRAIN,
        )
      self.assertEqual(serve_logits.shape, expected_logits.shape)
      self.assertTrue(bool(jnp.all(jnp.isfinite(serve_logits))))
      np.testing.assert_allclose(
          np.asarray(serve_logits, dtype=np.float32),
          np.asarray(expected_logits, dtype=np.float32),
          rtol=1e-2,
          atol=1e-2,
      )

  def test_routed_moe_aqt_preinit_prefused_and_capacity_factor(self):
    """Covers RoutedMoE AQT pre-init with prefused weights and capacity_factor > 0."""
    base_yml = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")
    base_args = [
        sys.argv[0],
        base_yml,
        "model_name=deepseek2-16b",
        "override_model_config=true",
        "base_emb_dim=8",
        "base_mlp_dim=16",
        "base_moe_mlp_dim=8",
        "num_experts=4",
        "num_experts_per_tok=2",
        "ici_fsdp_parallelism=1",
        "ici_autoregressive_parallelism=1",
        "ici_tensor_parallelism=-1",
        "quantization=int8",
        "sparse_matmul=false",
        "enable_checkpointing=false",
        "skip_jax_distributed_system=true",
    ]
    x = jnp.ones((1, 2, 8), dtype=jnp.float32)

    # 1. prefuse_moe_weights=True in convert and serve modes.
    cfg_prefused = pyconfig.initialize(base_args + ["prefuse_moe_weights=true"])
    mesh = maxtext_utils.get_mesh_from_config(cfg_prefused)
    run_layer = nnx.jit(lambda m, inp: m(inp))
    for mode_str in ("convert", "serve"):
      quant = quantizations.configure_quantization(cfg_prefused, mode_str)
      with mesh, logical_axis_rules(cfg_prefused.logical_axis_rules):
        layer = moe_lib.RoutedMoE(
            config=cfg_prefused,
            num_experts=cfg_prefused.num_experts,
            num_experts_per_tok=cfg_prefused.num_experts_per_tok,
            mesh=mesh,
            kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", None),
            intermediate_dim=cfg_prefused.moe_mlp_dim,
            dtype=cfg_prefused.dtype,
            weight_dtype=cfg_prefused.weight_dtype,
            quant=quant,
            rngs=maxtext_utils_nnx.create_nnx_rngs(cfg_prefused, rng_key=jax.random.PRNGKey(0)),
        )
        for name in ("quant_einsum_wi_0", "quant_einsum_wi_1", "quant_einsum_wo"):
          self.assertTrue(hasattr(layer, name))
        out, _, _ = run_layer(layer, x)
        self.assertEqual(out.shape, x.shape)

    # 2. capacity_factor > 0 in train, inference, convert, and serve modes.
    for call_mode, quant_mode_str, expect_dispatch, run_forward in (
        ("train", "train", True, False),
        ("inference", "train", False, False),
        ("train", "convert", False, True),
        ("train", "serve", False, True),
    ):
      cfg_cap = pyconfig.initialize(base_args + ["capacity_factor=1.0", f"model_call_mode={call_mode}"])
      quant = quantizations.configure_quantization(cfg_cap, quant_mode_str)
      with mesh, logical_axis_rules(cfg_cap.logical_axis_rules):
        layer = moe_lib.RoutedMoE(
            config=cfg_cap,
            num_experts=cfg_cap.num_experts,
            num_experts_per_tok=cfg_cap.num_experts_per_tok,
            mesh=mesh,
            kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", None),
            intermediate_dim=cfg_cap.moe_mlp_dim,
            dtype=cfg_cap.dtype,
            weight_dtype=cfg_cap.weight_dtype,
            quant=quant,
            rngs=maxtext_utils_nnx.create_nnx_rngs(cfg_cap, rng_key=jax.random.PRNGKey(0)),
        )
        for name in ("quant_einsum_wi_0", "quant_einsum_wi_1", "quant_einsum_wo"):
          self.assertTrue(hasattr(layer, name))
        self.assertEqual(hasattr(layer, "quant_einsum_dispatch"), expect_dispatch)
        self.assertEqual(hasattr(layer, "quant_einsum_combine"), expect_dispatch)
        if run_forward:
          out, _, _ = run_layer(layer, x)
          self.assertEqual(out.shape, x.shape)
          self.assertFalse(hasattr(layer, "quant_einsum_dispatch"))
          self.assertFalse(hasattr(layer, "quant_einsum_combine"))

  def test_routed_moe_fuse_expert_scales_raises_in_serve_mode(self):
    """Gemma4 RoutedMoE with fuse_expert_scales=True must fail loudly in serve mode."""
    base_yml = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")
    cfg = pyconfig.initialize(
        [
            sys.argv[0],
            base_yml,
            "model_name=gemma4-26b",
            "override_model_config=true",
            "base_emb_dim=8",
            "base_mlp_dim=16",
            "base_moe_mlp_dim=8",
            "num_experts=4",
            "num_experts_per_tok=2",
            "ici_fsdp_parallelism=1",
            "ici_autoregressive_parallelism=1",
            "ici_tensor_parallelism=-1",
            "quantization=int8",
            "sparse_matmul=false",
            "model_call_mode=inference",
            "fuse_expert_scales=true",
            "enable_checkpointing=false",
            "skip_jax_distributed_system=true",
        ]
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    quant = quantizations.configure_quantization(cfg, "serve")
    with mesh, logical_axis_rules(cfg.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "fuse_expert_scales=True"):
        moe_lib.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            quant=quant,
            rngs=maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.PRNGKey(0)),
        )

  def test_copy_kernel_leaves_raises_on_shape_mismatch(self):
    """_copy_kernel_leaves_ raises ValueError on mismatched parameter shapes."""

    class _Dummy(nnx.Module):

      def __init__(self, shape):
        self.kernel = nnx.Param(jnp.zeros(shape, dtype=jnp.float32))

    src = _Dummy((2, 3))
    dst = _Dummy((2, 4))
    with self.assertRaisesRegex(ValueError, "Shape mismatch copying"):
      LayerwiseQuantization._copy_kernel_leaves_(dst, src)  # pylint: disable=protected-access


if __name__ == "__main__":
  absltest.main()
