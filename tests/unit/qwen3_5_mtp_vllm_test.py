# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Qwen3.5 Multi-Token Prediction (MTP) in MaxText and vLLM adapter."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from safetensors.numpy import save_file
import yaml


class _AutoStubModule(types.ModuleType):
  """Lightweight module stub for optional dependencies not installed in minimal CPU test envs."""

  def __init__(self, name: str):
    super().__init__(name)
    self.__path__ = []

  def __getattr__(self, name: str):
    if name.startswith("__"):
      raise AttributeError(name)
    child = _AutoStubModule(f"{self.__name__}.{name}")
    sys.modules[child.__name__] = child
    setattr(self, name, child)
    return child

  def __call__(self, *args, **kwargs):
    return self

  def __or__(self, other):
    return object

  def __ror__(self, other):
    return object

  def __mro_entries__(self, bases):
    return (object,)


_STUB_SNAPSHOT: dict[str, object] = {}
_ATTR_SNAPSHOT: list[tuple[object, str, object]] = []
_MISSING = object()
_STUBBED_ADAPTER_DEPS = False

# Populated in setUpModule so importing this test module has zero sys.modules side effects.
logical_axis_rules = None
param_mapping = None
hf_shape = None
AttentionType = None
AudioDecoderBlockType = None
DecoderBlockType = None
MODEL_MODE_AUTOREGRESSIVE = None
override_draft_arch_for_maxtext_mtp = None
adapter = None
mtp = None
multi_token_prediction = None
Embed = None
DenseGeneral = None
qwen3 = None
qwen3_5 = None


def _save_attr(obj: object, attr: str) -> None:
  _ATTR_SNAPSHOT.append((obj, attr, vars(obj).get(attr, _MISSING)))


def _install_test_stubs() -> None:
  """Installs scoped stubs for optional deps absent in minimal CPU envs, saving state for teardown."""
  global _STUBBED_ADAPTER_DEPS  # pylint: disable=global-statement

  _STUB_SNAPSHOT.clear()
  _ATTR_SNAPSHOT.clear()
  _STUBBED_ADAPTER_DEPS = False

  def _set_module(name: str, mod: types.ModuleType) -> types.ModuleType:
    if name not in _STUB_SNAPSHOT:
      _STUB_SNAPSHOT[name] = sys.modules.get(name, _MISSING)
    sys.modules[name] = mod
    return mod

  if importlib.util.find_spec("omegaconf") is None:
    oc = types.ModuleType("omegaconf")
    oc.DictConfig = dict
    oc.OmegaConf = types.SimpleNamespace(
        load=lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8")),
        create=lambda obj=None: obj or {},
        to_container=lambda cfg, resolve=True: cfg,
        from_cli=lambda args: {
            k: yaml.safe_load(v) for a in (args or ()) if "=" in str(a) for k, v in [str(a).split("=", 1)]
        },
        merge=lambda *cfgs: {k: v for c in cfgs if isinstance(c, dict) for k, v in c.items()},
    )
    _set_module("omegaconf", oc)

  missing_roots = {
      r for r in ("aqt", "grain", "drjax", "tokamax", "ml_collections") if importlib.util.find_spec(r) is None
  }
  for pkg in (
      "aqt.jax.v2.aqt_tensor",
      "aqt.jax.v2.config",
      "aqt.jax.v2.flax.aqt_flax",
      "aqt.jax.v2.tiled_dot_general",
      "aqt.jax.v2.calibration",
      "grain.python",
      "grain._src.python.dataset.sources.tfrecord_dataset",
      "drjax",
      "tokamax",
      "ml_collections",
  ):
    if pkg.split(".", maxsplit=1)[0] in missing_roots:
      parts = pkg.split(".")
      for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        mod = sys.modules.get(sub)
        if mod is None:
          mod = _set_module(sub, _AutoStubModule(sub))
        if i > 1:
          setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
      if pkg == "aqt.jax.v2.aqt_tensor":
        sys.modules[pkg].QTensor = type("QTensor", (), {})
      if pkg == "grain.python":
        for cls_name in (
            "MapTransform",
            "RandomMapTransform",
            "FilterTransform",
            "FlatMapTransform",
            "RandomAccessDataSource",
            "IterDataset",
            "MapDataset",
        ):
          setattr(sys.modules["grain"], cls_name, object)
          setattr(sys.modules["grain.python"], cls_name, object)

  try:
    from orbax.checkpoint import v1 as ocp  # pylint: disable=import-outside-toplevel

    if not hasattr(ocp.training, "pathways"):
      _save_attr(ocp.training, "pathways")
      ocp.training.pathways = types.SimpleNamespace(Snapshotter=object)
  except ImportError:
    pass

  try:
    import qwix  # pylint: disable=import-outside-toplevel
    import qwix._src.core as qwix_core  # pylint: disable=import-outside-toplevel

    for mod, attr, name in ((qwix_core, "sparsity", "qwix._src.core.sparsity"), (qwix, "contrib", "qwix.contrib")):
      if not hasattr(mod, attr):
        _save_attr(mod, attr)
        stub = _AutoStubModule(name)
        setattr(mod, attr, stub)
        _set_module(name, stub)
    if not hasattr(qwix, "einsum"):
      _save_attr(qwix, "einsum")
      qwix.einsum = jnp.einsum
    if "qwix.contrib.sparsity" not in sys.modules:
      _set_module("qwix.contrib.sparsity", _AutoStubModule("qwix.contrib.sparsity"))
  except ImportError:
    pass

  try:
    from jax.experimental import xla_metadata  # pylint: disable=import-outside-toplevel

    if not hasattr(xla_metadata, "must_fuse_call"):
      _save_attr(xla_metadata, "must_fuse_call")
      xla_metadata.must_fuse_call = lambda f, *a, **k: f
  except ImportError:
    pass

  try:
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    if not hasattr(pltpu, "PipelineStep"):
      _save_attr(pltpu, "PipelineStep")
      pltpu.PipelineStep = object
  except ImportError:
    pass

  # Use real tpu_inference/vllm when cleanly importable; only stub (and restore in tearDownModule) if absent/unusable.
  adapter_deps_ready = False
  pre_probe_modules = set(sys.modules)
  try:
    import tpu_inference.layers.common.attention_metadata  # pylint: disable=import-outside-toplevel,unused-import
    import tpu_inference.models.common.model_loader  # pylint: disable=import-outside-toplevel,unused-import
    import vllm.config  # pylint: disable=import-outside-toplevel,unused-import

    adapter_deps_ready = True
  except Exception:  # pylint: disable=broad-exception-caught
    for mod_name in set(sys.modules) - pre_probe_modules:
      if mod_name.startswith(("vllm", "tpu_inference")):
        sys.modules.pop(mod_name, None)

  if not adapter_deps_ready:
    _STUBBED_ADAPTER_DEPS = True
    for name in (
        "tpu_inference",
        "tpu_inference.logger",
        "tpu_inference.layers",
        "tpu_inference.layers.common",
        "tpu_inference.layers.common.attention_metadata",
        "tpu_inference.models",
        "tpu_inference.models.common",
        "tpu_inference.models.common.model_loader",
        "tpu_inference.models.jax",
        "tpu_inference.models.jax.utils",
        "tpu_inference.models.jax.utils.multi_modal_utils",
        "tpu_inference.runner",
        "tpu_inference.runner.kv_cache",
        "tpu_inference.runner.kv_cache_manager",
        "tpu_inference.utils",
        "vllm",
        "vllm.config",
    ):
      _set_module(name, _AutoStubModule(name))
    sys.modules["tpu_inference.logger"].init_logger = lambda *a, **k: types.SimpleNamespace(info=lambda *a, **k: None)
    sys.modules["tpu_inference.models.common.model_loader"].register_model = lambda *a, **k: None
    sys.modules["tpu_inference.models.jax.utils.multi_modal_utils"].merge_multimodal_embeddings = lambda *a, **k: None
    sys.modules["tpu_inference.layers.common.attention_metadata"].AttentionMetadata = types.SimpleNamespace
    sys.modules["vllm.config"].VllmConfig = types.SimpleNamespace


def setUpModule():
  """Installs scoped stubs (when optional deps are absent) and imports modules under test."""
  # pylint: disable=global-statement,import-outside-toplevel
  global logical_axis_rules, param_mapping, hf_shape
  global AttentionType, AudioDecoderBlockType, DecoderBlockType, MODEL_MODE_AUTOREGRESSIVE
  global override_draft_arch_for_maxtext_mtp, adapter, mtp, multi_token_prediction
  global Embed, DenseGeneral, qwen3, qwen3_5

  _install_test_stubs()
  from flax.linen import logical_axis_rules as _logical_axis_rules
  from maxtext.checkpoint_conversion.utils import hf_shape as _hf_shape, param_mapping as _param_mapping
  from maxtext.common.common_types import (
      AttentionType as _AttentionType,
      AudioDecoderBlockType as _AudioDecoderBlockType,
      DecoderBlockType as _DecoderBlockType,
      MODEL_MODE_AUTOREGRESSIVE as _MODEL_MODE_AUTOREGRESSIVE,
  )
  from maxtext.integration.vllm.hybrid_cache_utils import (
      override_draft_arch_for_maxtext_mtp as _override_draft_arch_for_maxtext_mtp,
  )
  from maxtext.integration.vllm.maxtext_vllm_adapter import adapter as _adapter, mtp as _mtp
  from maxtext.layers import multi_token_prediction as _multi_token_prediction
  from maxtext.layers.embeddings import Embed as _Embed
  from maxtext.layers.linears import DenseGeneral as _DenseGeneral
  from maxtext.models import qwen3 as _qwen3, qwen3_5 as _qwen3_5

  logical_axis_rules = _logical_axis_rules
  param_mapping = _param_mapping
  hf_shape = _hf_shape
  AttentionType = _AttentionType
  AudioDecoderBlockType = _AudioDecoderBlockType
  DecoderBlockType = _DecoderBlockType
  MODEL_MODE_AUTOREGRESSIVE = _MODEL_MODE_AUTOREGRESSIVE
  override_draft_arch_for_maxtext_mtp = _override_draft_arch_for_maxtext_mtp
  adapter = _adapter
  mtp = _mtp
  multi_token_prediction = _multi_token_prediction
  Embed = _Embed
  DenseGeneral = _DenseGeneral
  qwen3 = _qwen3
  qwen3_5 = _qwen3_5


def tearDownModule():
  """Restores sys.modules and patched attributes so later tests in the same worker see clean state."""
  for obj, attr, prev in reversed(_ATTR_SNAPSHOT):
    if prev is _MISSING:
      vars(obj).pop(attr, None)
    else:
      setattr(obj, attr, prev)
  _ATTR_SNAPSHOT.clear()

  if _STUBBED_ADAPTER_DEPS and adapter is not None and adapter.__package__:
    adapter_pkg = adapter.__package__
    for mod_name in [m for m in list(sys.modules) if m == adapter_pkg or m.startswith(f"{adapter_pkg}.")]:
      sys.modules.pop(mod_name, None)

  for name, prev in _STUB_SNAPSHOT.items():
    if prev is _MISSING:
      sys.modules.pop(name, None)
    else:
      sys.modules[name] = prev
  # Also drop any auto-generated child stub modules under stubbed roots.
  for name in [m for m, mod in list(sys.modules.items()) if isinstance(mod, _AutoStubModule)]:
    sys.modules.pop(name, None)
  _STUB_SNAPSHOT.clear()


class _DummyCfg(types.SimpleNamespace):

  def __getattr__(self, name: str):
    if name.startswith("__"):
      raise AttributeError(name)
    return False


def _make_dummy_cfg() -> _DummyCfg:
  """Builds a minimal Qwen3.5 config backed by base.yml defaults for single-device CPU tests."""
  base_yml = Path(__file__).resolve().parents[2] / "src" / "maxtext" / "configs" / "base.yml"
  defaults = yaml.safe_load(base_yml.read_text(encoding="utf-8")) if base_yml.is_file() else {}
  defaults.update(
      decoder_block=DecoderBlockType.QWEN3_5,
      audio_decoder_block=AudioDecoderBlockType.NONE,
      model_name="qwen3.5-35b-a3b",
      dtype=jnp.float32,
      weight_dtype=jnp.float32,
      shard_mode="auto",
      scan_layers=True,
      emb_dim=32,
      head_dim=8,
      base_num_query_heads=4,
      base_num_kv_heads=2,
      num_query_heads=4,
      num_kv_heads=2,
      base_num_decoder_layers=4,
      num_decoder_layers=4,
      inhomogeneous_layer_cycle_interval=4,
      full_attention_interval=4,
      max_position_embeddings=128,
      max_target_length=64,
      max_prefill_predict_length=32,
      micro_batch_size_to_train_on=1,
      partial_rotary_factor=0.25,
      attention="dot_product",
      attention_type=AttentionType.GLOBAL.value,
      use_qk_norm=True,
      num_experts=4,
      num_experts_per_tok=2,
      base_moe_mlp_dim=16,
      moe_mlp_dim=16,
      padded_base_moe_mlp_dim=16,
      shared_experts=1,
      mlp_activations=["silu", "linear"],
      norm_topk_prob=True,
      sparse_matmul=False,
      vocab_size=64,
      logits_via_embedding=False,
      mtp_num_layers=1,
      logical_axis_rules=[],
      lora=types.SimpleNamespace(enable_lora=False, lora_restore_path=None),
  )
  return _DummyCfg(**defaults)


def _make_single_device_mesh(cfg) -> Mesh:
  axis_names = tuple(cfg.mesh_axes)
  return Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(axis_names)), axis_names)


class Qwen3_5MTPTest(unittest.TestCase):
  """Tests for Qwen3.5 Multi-Token Prediction layer, checkpoint mapping, and vLLM adapter."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_dummy_cfg()
    self.mesh = _make_single_device_mesh(self.cfg)
    self.rngs = nnx.Rngs(params=0, dropout=1, gating=2)

  def test_mtp_layer_uses_qwen3_next_rmsnorm_and_single_decoder_layer(self):
    """MultiTokenPredictionLayer for Qwen3.5 uses Qwen3NextRMSNorm (1+scale) and Qwen3_5DecoderLayer."""
    mtp_layer = multi_token_prediction.MultiTokenPredictionLayer(
        config=self.cfg,
        mesh=self.mesh,
        layer_number=1,
        transformer_layer_module=qwen3_5.Qwen3_5ScannableBlock,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        quant=None,
        rngs=self.rngs,
    )
    for norm in (mtp_layer.embedding_norm, mtp_layer.hidden_state_norm, mtp_layer.final_norm):
      self.assertIsInstance(norm, qwen3.RMSNorm)
      self.assertEqual(norm.scale_offset, 1.0)
    self.assertIsInstance(mtp_layer.transformer_layer, qwen3_5.Qwen3_5DecoderLayer)
    self.assertTrue(mtp_layer.transformer_layer.is_full_attention_layer)
    self.assertEqual(mtp_layer.transformer_layer.layer_idx, self.cfg.base_num_decoder_layers)

    # return_kv_cache=True must always return a (hidden, kv_cache) tuple even if the inner layer returns a bare tensor.
    bare_out = jnp.ones((1, 2, self.cfg.emb_dim), dtype=jnp.float32)
    with mock.patch.object(mtp_layer, "mtp_1_transformer_layer", return_value=bare_out):
      out_hidden, out_kv = mtp_layer(
          prev_hidden_state=bare_out,
          target_token_embedding=bare_out,
          position_ids=jnp.array([[0, 1]], dtype=jnp.int32),
          decoder_segment_ids=None,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          return_kv_cache=True,
      )
      np.testing.assert_allclose(out_hidden, bare_out)
      self.assertIsNone(out_kv)

  def test_qwen3_5_mtp_param_mapping_and_shapes(self):
    """QWEN3_5 param_mapping, hooks, and hf_shape include mtp_block.mtp_layer_1 when mtp_num_layers=1."""
    hf_cfg = {
        "text_config": {
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "num_experts": 4,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1,
        }
    }
    mapping = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg, self.cfg, scan_layers=False)
    hooks = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, self.cfg, scan_layers=False)
    shapes = hf_shape.QWEN3_5_HF_WEIGHTS_TO_SHAPE(hf_cfg)

    prefix = "params-mtp_block-mtp_layer_1"
    tl_prefix = f"{prefix}-mtp_1_transformer_layer"
    self.assertEqual(mapping[f"{prefix}-mtp_1_embedding_norm-scale"], "mtp.pre_fc_norm_embedding.weight")
    self.assertEqual(mapping[f"{prefix}-mtp_1_hidden_state_norm-scale"], "mtp.pre_fc_norm_hidden.weight")
    self.assertEqual(mapping[f"{prefix}-mtp_1_projection-kernel"], "mtp.fc.weight")
    self.assertEqual(mapping[f"{prefix}-mtp_1_final_norm-scale"], "mtp.norm.weight")
    # BF16 routed experts mirror main layers: fused 3D gate_up_proj + down_proj.
    wi_pair = (f"{tl_prefix}-mlp-routed_experts-wi_0", f"{tl_prefix}-mlp-routed_experts-wi_1")
    self.assertEqual(mapping[wi_pair], "mtp.layers.0.mlp.experts.gate_up_proj")
    self.assertEqual(mapping[f"{tl_prefix}-mlp-routed_experts-wo"], "mtp.layers.0.mlp.experts.down_proj")
    self.assertIn(f"{prefix}-mtp_1_projection-kernel", hooks)
    self.assertIn(wi_pair, hooks)
    self.assertIn(f"{tl_prefix}-mlp-routed_experts-wo", hooks)
    self.assertEqual(shapes["mtp.fc.weight"], [32, 64])
    self.assertEqual(shapes["mtp.layers.0.mlp.experts.gate_up_proj"], [4, 32, 32])
    self.assertEqual(shapes["mtp.layers.0.mlp.experts.down_proj"], [4, 32, 16])

    # Quantized FP8 MoE mapping/hooks use per-expert lists and include *_scale entries.
    quant_cfg = _make_dummy_cfg()
    quant_cfg.weight_dtype = "float8_e4m3fn"
    quant_cfg.unquantized_modules = ["mtp_projection"]
    q_mapping = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg, quant_cfg, scan_layers=False)
    q_hooks = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, quant_cfg, scan_layers=False)
    self.assertNotIn(f"{prefix}-mtp_1_projection-kernel_scale", q_mapping)
    self.assertEqual(len(q_mapping[f"{tl_prefix}-mlp-routed_experts-wi_0"]), 4)
    self.assertIn(f"{tl_prefix}-attention-attention-query-kernel_scale", q_mapping)
    self.assertIn(f"{tl_prefix}-mlp-routed_experts-wi_0_scale", q_mapping)
    self.assertIn(f"{tl_prefix}-mlp-routed_experts-wi_0_scale", q_hooks)

    # When mtp_projection is quantized (not in unquantized_modules), its kernel_scale is mapped too.
    quant_proj_cfg = _make_dummy_cfg()
    quant_proj_cfg.weight_dtype = "float8_e4m3fn"
    quant_proj_cfg.unquantized_modules = []
    qp_mapping = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg, quant_proj_cfg, scan_layers=False)
    qp_hooks = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, quant_proj_cfg, scan_layers=False)
    self.assertEqual(qp_mapping[f"{prefix}-mtp_1_projection-kernel_scale"], "mtp.fc.weight_scale_inv")
    self.assertIn(f"{prefix}-mtp_1_projection-kernel_scale", qp_hooks)

    # Dense Qwen3.5 (num_experts=1) maps dense MLP keys and shapes.
    dense_cfg = _make_dummy_cfg()
    dense_cfg.num_experts = 1
    dense_hf_cfg = {"text_config": {**hf_cfg["text_config"], "num_experts": 1, "intermediate_size": 64}}
    dense_mapping = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(dense_hf_cfg, dense_cfg, scan_layers=False)
    dense_hooks = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_HOOK_FN(dense_hf_cfg, dense_cfg, scan_layers=False)
    dense_shapes = hf_shape.QWEN3_5_HF_WEIGHTS_TO_SHAPE(dense_hf_cfg)
    self.assertEqual(dense_mapping[f"{tl_prefix}-mlp-wi_0-kernel"], "mtp.layers.0.mlp.gate_proj.weight")
    self.assertIn(f"{tl_prefix}-mlp-wi_0-kernel", dense_hooks)
    self.assertEqual(dense_shapes["mtp.layers.0.mlp.gate_proj.weight"], [64, 32])

    # Mock configs without an integer mtp_num_layers must not fail range(mtp_num_layers).
    mock_cfg = mock.Mock(
        use_multimodal=False,
        weight_dtype="bfloat16",
        num_decoder_layers=4,
        num_experts=4,
        inhomogeneous_layer_cycle_interval=4,
    )
    mock_mapping = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg, mock_cfg, scan_layers=False)
    self.assertNotIn(f"{prefix}-mtp_1_projection-kernel", mock_mapping)

  def test_target_model_normalizes_hidden_once_for_mtp(self):
    """MaxTextForCausalLM.__call__ returns post-norm hidden for MTP and compute_logits passes normalize_y=False."""
    raw_hidden = jnp.ones((4, 1, self.cfg.emb_dim), dtype=jnp.float32) * 2.0
    norm_calls = []
    head_calls = []

    def _apply_norm(x):
      norm_calls.append(("apply_decoder_norm", x.shape))
      return x * 2.5

    def _decoder_norm(x):
      norm_calls.append(("decoder_norm", x.shape))
      return x * 2.5

    def _apply_output_head(shared_embedding, y, deterministic, model_mode, normalize_y=True):
      del shared_embedding, deterministic, model_mode
      head_calls.append(normalize_y)
      if normalize_y:
        y = _apply_norm(y)
      return y * 3.0

    dummy_kv = [jnp.zeros((1, 4, 2, 8))]

    class _DummyMaxTextModel(nnx.Module):
      """Minimal target model stub verifying norm and output-head calls."""

      def __init__(self):
        self.token_embedder = None
        self.decoder = types.SimpleNamespace(
            apply_decoder_norm=_apply_norm,
            decoder_norm=_decoder_norm,
            apply_output_head=_apply_output_head,
        )

      def __call__(self, *args, **kwargs):
        del args, kwargs
        return raw_hidden, dummy_kv, None

    dummy_self = types.SimpleNamespace(
        cfg=self.cfg,
        maxtext_config=self.cfg,
        mesh=self.mesh,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        model=_DummyMaxTextModel(),
        vllm_config=types.SimpleNamespace(speculative_config=None),
    )
    attn_meta = types.SimpleNamespace(
        input_positions=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        seq_lens=jnp.array([4], dtype=jnp.int32),
    )

    _, hidden_out, aux_out, _ = adapter.MaxTextForCausalLM.__call__(  # pylint: disable=unnecessary-dunder-call
        dummy_self, kv_caches=dummy_kv, input_ids=jnp.zeros((4,), dtype=jnp.int32), attention_metadata=attn_meta
    )
    self.assertEqual(aux_out, [])
    np.testing.assert_allclose(hidden_out, raw_hidden.reshape(-1, self.cfg.emb_dim))
    baseline_logits = adapter.MaxTextForCausalLM.compute_logits(dummy_self, hidden_out)
    self.assertEqual(head_calls, [True])
    self.assertEqual(norm_calls, [("apply_decoder_norm", (4, 1, self.cfg.emb_dim))])

    # Non-hidden-state speculative methods like ngram must not emit unused aux_hidden_states.
    dummy_self.vllm_config = types.SimpleNamespace(speculative_config=types.SimpleNamespace(method="ngram"))
    _, hidden_out, aux_out, _ = adapter.MaxTextForCausalLM.__call__(  # pylint: disable=unnecessary-dunder-call
        dummy_self, kv_caches=dummy_kv, input_ids=jnp.zeros((4,), dtype=jnp.int32), attention_metadata=attn_meta
    )
    self.assertEqual(aux_out, [])

    # Hidden-state drafters like eagle3 receive raw hidden states.
    dummy_self.vllm_config = types.SimpleNamespace(speculative_config=types.SimpleNamespace(method="eagle3"))
    _, hidden_out, aux_out, _ = adapter.MaxTextForCausalLM.__call__(  # pylint: disable=unnecessary-dunder-call
        dummy_self, kv_caches=dummy_kv, input_ids=jnp.zeros((4,), dtype=jnp.int32), attention_metadata=attn_meta
    )
    self.assertEqual(len(aux_out), 1)
    np.testing.assert_allclose(aux_out[0], raw_hidden.reshape(-1, self.cfg.emb_dim))

    # MTP normalizes 3D hidden once via apply_decoder_norm in __call__ (leaving aux empty) and skips norm in compute_logits.
    norm_calls.clear()
    head_calls.clear()
    dummy_self.vllm_config = types.SimpleNamespace(speculative_config=types.SimpleNamespace(method="mtp"))
    _, hidden_out, aux_out, _ = adapter.MaxTextForCausalLM.__call__(  # pylint: disable=unnecessary-dunder-call
        dummy_self, kv_caches=dummy_kv, input_ids=jnp.zeros((4,), dtype=jnp.int32), attention_metadata=attn_meta
    )
    expected_normed = (raw_hidden * 2.5).reshape(-1, self.cfg.emb_dim)
    np.testing.assert_allclose(hidden_out, expected_normed)
    self.assertEqual(aux_out, [])
    mtp_logits = adapter.MaxTextForCausalLM.compute_logits(dummy_self, hidden_out)
    self.assertEqual(head_calls, [False])
    self.assertEqual(norm_calls, [("apply_decoder_norm", (4, 1, self.cfg.emb_dim))])
    np.testing.assert_allclose(mtp_logits, baseline_logits)

    # Decoders that cannot pass normalize_y=False (e.g. use_m3_model=True) fall back to aux_hidden_states.
    norm_calls.clear()
    m3_cfg = _make_dummy_cfg()
    m3_cfg.use_m3_model = True
    dummy_self.maxtext_config = m3_cfg
    _, hidden_out, aux_out, _ = adapter.MaxTextForCausalLM.__call__(  # pylint: disable=unnecessary-dunder-call
        dummy_self, kv_caches=dummy_kv, input_ids=jnp.zeros((4,), dtype=jnp.int32), attention_metadata=attn_meta
    )
    np.testing.assert_allclose(hidden_out, raw_hidden.reshape(-1, self.cfg.emb_dim))
    self.assertEqual(len(aux_out), 1)
    np.testing.assert_allclose(aux_out[0], expected_normed)
    self.assertEqual(norm_calls, [("decoder_norm", (4, self.cfg.emb_dim))])

  def test_generate_maxtext_config_enables_mtp_num_layers(self):
    """generate_maxtext_config sets mtp_num_layers=1 only for is_draft_model=True and propagates vllm_num_spec_tokens."""
    vllm_config = types.SimpleNamespace(
        additional_config={"maxtext_config": {"model_name": "qwen3.5-35b-a3b", "load_parameters_path": "/ckpt"}},
        load_config=types.SimpleNamespace(load_format="auto"),
        sharding_config=types.SimpleNamespace(tp_size=1, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
        parallel_config=types.SimpleNamespace(enable_expert_parallel=False),
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(num_key_value_heads=2, moe_intermediate_size=16),
            max_model_len=128,
            get_hf_config_path=lambda: "/tmp/fake_hf_config",
        ),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=128),
        cache_config=types.SimpleNamespace(block_size=16),
        speculative_config=types.SimpleNamespace(method="mtp", num_speculative_tokens=3),
    )
    target_kwargs = {}
    with mock.patch.object(
        adapter.pyconfig, "initialize", side_effect=lambda argv, **kw: target_kwargs.update(kw) or self.cfg
    ):
      adapter.generate_maxtext_config(vllm_config)
    self.assertIsNone(target_kwargs.get("mtp_num_layers"))
    self.assertEqual(target_kwargs.get("vllm_num_spec_tokens"), 3)
    self.assertEqual(target_kwargs.get("load_parameters_path"), "/ckpt")

    draft_kwargs = {}
    with mock.patch.object(
        adapter.pyconfig, "initialize", side_effect=lambda argv, **kw: draft_kwargs.update(kw) or self.cfg
    ):
      adapter.generate_maxtext_config(vllm_config, is_draft_model=True)
    self.assertEqual(draft_kwargs.get("mtp_num_layers"), 1)
    self.assertEqual(draft_kwargs.get("vllm_num_spec_tokens"), 3)
    self.assertEqual(draft_kwargs.get("load_parameters_path"), "")

  def test_maxtext_mtp_for_causal_lm_forward_logits_and_weight_binding(self):
    """MaxTextMTPForCausalLM runs standalone MTP forward/logits and zero-copy binds target weights (incl. RL resync)."""
    dim = self.cfg.emb_dim
    target_lm_head_val = jnp.ones((dim, self.cfg.vocab_size), dtype=jnp.float32) * 0.2
    target_embed_val = jnp.arange(self.cfg.vocab_size * dim, dtype=jnp.float32).reshape(self.cfg.vocab_size, dim) * 0.01

    class _FakeDecoder(nnx.Module):
      """Minimal decoder stub holding a logits_dense projection."""

      def __init__(self, cfg, rngs):
        self.logits_dense = DenseGeneral(
            in_features_shape=dim,
            out_features_shape=cfg.vocab_size,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )
        self.logits_dense.kernel[...] = jnp.copy(target_lm_head_val)

    class _FakeMaxTextModel(nnx.Module):
      """Minimal target model stub exposing token_embedder and decoder."""

      def __init__(self, cfg, mesh, rngs):
        self.token_embedder = Embed(
            mesh=mesh,
            num_embeddings=cfg.vocab_size,
            num_features=dim,
            dtype=jnp.float32,
            attend_dtype=jnp.float32,
            embedding_init=jax.nn.initializers.zeros,
            config=cfg,
            rngs=rngs,
        )
        self.token_embedder.embedding[...] = jnp.copy(target_embed_val)
        self.decoder = _FakeDecoder(cfg, rngs)

    draft_hf_config = types.SimpleNamespace(architectures=["Qwen3_5MoeMTP"])
    draft_model_config = types.SimpleNamespace(hf_config=draft_hf_config, _architecture="Qwen3_5MoeMTP")
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            model="",
            trust_remote_code=True,
            hf_text_config=types.SimpleNamespace(full_attention_interval=4),
        ),
        load_config=types.SimpleNamespace(load_format="dummy"),
        cache_config=types.SimpleNamespace(block_size=16, cache_dtype="auto"),
        speculative_config=types.SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            draft_model_config=draft_model_config,
        ),
        additional_config={},
    )
    fake_trunk = _FakeMaxTextModel(self.cfg, self.mesh, self.rngs)
    with (
        mock.patch.object(adapter, "generate_maxtext_config", return_value=self.cfg),
        mock.patch.object(adapter.model_creation_utils, "from_pretrained", return_value=fake_trunk),
    ):
      target_model = adapter.MaxTextForCausalLM(vllm_config, jax.random.key(0), self.mesh)
      target_model.load_weights(jax.random.key(42))

    # Target model stays MTP-free; draft routing is handled once in register_maxtext_hybrid_model_config.
    self.assertFalse(hasattr(target_model, "mtp_forward"))

    with mock.patch.object(mtp, "generate_maxtext_config", return_value=self.cfg):
      draft_model = mtp.MaxTextMTPForCausalLM(vllm_config, jax.random.key(1), self.mesh)
      draft_model.load_weights(jax.random.key(7))

    self.assertIsNotNone(draft_model.mtp_layer)
    # Shared embedding / LM head holders use 0-D scalar placeholders until bind_target_weights().
    self.assertEqual(draft_model.token_embedder.embedding[...].shape, ())
    self.assertEqual(draft_model.logits_dense.kernel[...].shape, ())
    # Executing or computing logits before bind_target_weights() must fail with a clear RuntimeError.
    with self.assertRaisesRegex(RuntimeError, "bind_target_weights"):
      draft_model(
          kv_caches=[],
          input_ids=jnp.array([1, 2], dtype=jnp.int32),
          hidden_states=jnp.ones((2, dim), dtype=jnp.float32),
      )
    with self.assertRaisesRegex(RuntimeError, "bind_target_weights"):
      draft_model.compute_logits(jnp.ones((2, dim), dtype=jnp.float32))

    # Simulate tpu-inference's `@nnx.jit(donate_argnums=(0,))` create_jit_model before binding.
    @nnx.jit(donate_argnums=(0,))
    def _create_jit_model(model: nnx.Module) -> nnx.Module:
      state = nnx.state(model)
      nnx.update(model, state)
      return model

    draft_model = _create_jit_model(draft_model)
    # Keep __call__ free of `spec_step_idx` / `**kwargs` so tpu-inference's
    # `wrapped_model_fn` strips `spec_step_idx` instead of compiling per step.
    call_sig = inspect.signature(mtp.MaxTextMTPForCausalLM.__call__)
    self.assertNotIn("spec_step_idx", call_sig.parameters)
    self.assertFalse(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in call_sig.parameters.values()))
    _, target_state = nnx.split(target_model)
    draft_graphdef, draft_state = nnx.split(draft_model)
    draft_treedef = jax.tree_util.tree_structure(draft_state)
    draft_model.bind_target_weights(draft_state, target_state)
    draft_leaves = tuple(jax.tree_util.tree_leaves(draft_state))
    bound_draft = nnx.merge(draft_graphdef, jax.tree_util.tree_unflatten(draft_treedef, draft_leaves))

    # Bound draft uses target's embedding & lm_head zero-copy.
    np.testing.assert_allclose(bound_draft.token_embedder.embedding[...], target_embed_val)
    hidden = jnp.ones((4, dim), dtype=jnp.float32)
    logits = bound_draft.compute_logits(hidden)
    np.testing.assert_allclose(logits, jnp.dot(hidden, target_lm_head_val), rtol=1e-5, atol=1e-5)

    # Simulate an RL policy weight sync updating target lm_head; re-binding updates draft_state.
    updated_lm_head_val = jnp.ones((dim, self.cfg.vocab_size), dtype=jnp.float32) * 0.5
    target_state["model"]["decoder"]["logits_dense"]["kernel"].value = updated_lm_head_val
    draft_model.bind_target_weights(draft_state, target_state)
    bound_draft = nnx.merge(draft_graphdef, draft_state)
    logits_after_sync = bound_draft.compute_logits(hidden)
    np.testing.assert_allclose(logits_after_sync, jnp.dot(hidden, updated_lm_head_val), rtol=1e-5, atol=1e-5)

    # Missing shared weights in target_state must fail loudly rather than leaving 0-D scalar placeholders.
    with self.assertRaises(KeyError):
      draft_model.bind_target_weights(draft_state, {"model": {"decoder": {}}})
    with self.assertRaises(KeyError):
      draft_model.bind_target_weights(
          draft_state,
          {"model": {"token_embedder": target_state["model"]["token_embedder"], "decoder": {}}},
      )

    # Quantized logits_dense must bind kernel_scale alongside kernel (and raise KeyError if missing).
    quant_cfg = _make_dummy_cfg()
    quant_cfg.dtype = jnp.bfloat16
    quant_cfg.weight_dtype = "float8_e4m3fn"
    quant_cfg.weight_block_size = 8
    quant_cfg.unquantized_modules = ["norm", "gate", "shared_expert_gate", "mtp_projection"]
    with mock.patch.object(mtp, "generate_maxtext_config", return_value=quant_cfg):
      quant_draft = mtp.MaxTextMTPForCausalLM(vllm_config, jax.random.key(2), self.mesh)
      quant_draft.load_weights(jax.random.key(8))
    self.assertEqual(quant_draft.logits_dense.kernel_scale[...].shape, ())
    q_graphdef, q_draft_state = nnx.split(quant_draft)
    q_kernel = jnp.ones((dim, quant_cfg.vocab_size), dtype=jnp.float8_e4m3fn)
    q_scale = jnp.full((dim // 8, quant_cfg.vocab_size // 8), 2.5, dtype=jnp.float32)
    q_target_state = {
        "model": {
            "token_embedder": {"embedding": nnx.Param(target_embed_val)},
            "decoder": {"logits_dense": {"kernel": nnx.Param(q_kernel), "kernel_scale": nnx.Param(q_scale)}},
        }
    }
    quant_draft.bind_target_weights(q_draft_state, q_target_state)
    bound_q_draft = nnx.merge(q_graphdef, q_draft_state)
    np.testing.assert_allclose(np.asarray(bound_q_draft.logits_dense.kernel_scale[...]), np.asarray(q_scale))
    q_logits = bound_q_draft.compute_logits(jnp.ones((2, dim), dtype=jnp.bfloat16))
    np.testing.assert_allclose(np.asarray(q_logits, dtype=np.float32), float(dim) * 2.5, rtol=1e-2, atol=1e-2)
    with self.assertRaises(KeyError):
      quant_draft.bind_target_weights(
          q_draft_state,
          {
              "model": {
                  "token_embedder": {"embedding": nnx.Param(target_embed_val)},
                  "decoder": {"logits_dense": {"kernel": nnx.Param(q_kernel)}},
              }
          },
      )

    raw_decoder_out = jnp.ones((4, 1, dim), dtype=jnp.float32) * 2.0
    updated_draft_kv = jnp.ones((1, 4, 2, 8), dtype=jnp.float32)
    with mock.patch.object(
        bound_draft.mtp_layer, "mtp_1_transformer_layer", return_value=(raw_decoder_out, updated_draft_kv)
    ):
      new_kv_caches, out_hidden, residual_list, aux = bound_draft(
          kv_caches=[jnp.zeros((1, 4, 2, 8), dtype=jnp.float32)],
          input_ids=jnp.array([1, 2, 3, 4], dtype=jnp.int32),
          hidden_states=jnp.ones((4, dim), dtype=jnp.float32),
          attention_metadata=types.SimpleNamespace(
              input_positions=jnp.array([0, 1, 2, 3], dtype=jnp.int32),
              seq_lens=jnp.array([4], dtype=jnp.int32),
          ),
          _layer_name_to_kvcache_index={"draft_layer.0": 0},
      )
      np.testing.assert_allclose(new_kv_caches[0], updated_draft_kv)
      expected_normed = bound_draft.mtp_layer.final_norm(raw_decoder_out).reshape(4, dim)
      np.testing.assert_allclose(out_hidden, expected_normed, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(residual_list[0], expected_normed, rtol=1e-5, atol=1e-5)
      self.assertIsNone(aux)

    # Tied-embedding draft logits (logits_via_embedding=True) guard unbound embeddings and project via embedding.
    tied_cfg = _make_dummy_cfg()
    tied_cfg.logits_via_embedding = True
    with mock.patch.object(mtp, "generate_maxtext_config", return_value=tied_cfg):
      tied_draft = mtp.MaxTextMTPForCausalLM(vllm_config, jax.random.key(3), self.mesh)
      tied_draft.load_weights(jax.random.key(9))
    self.assertIsNone(tied_draft.logits_dense)
    with self.assertRaisesRegex(RuntimeError, "bind_target_weights"):
      tied_draft.compute_logits(jnp.ones((2, dim), dtype=jnp.float32))
    tied_gd, tied_state = nnx.split(tied_draft)
    tied_draft.bind_target_weights(tied_state, target_state)
    bound_tied = nnx.merge(tied_gd, tied_state)
    tied_logits = bound_tied.compute_logits(hidden)
    expected_tied = jnp.dot(hidden, target_embed_val.T)
    if tied_cfg.normalize_embedding_logits:
      expected_tied = expected_tied / jnp.sqrt(dim)
    np.testing.assert_allclose(tied_logits, expected_tied, rtol=1e-3, atol=1e-3)

  def test_mtp_unmocked_qwen3_5_decoder_layer_forward(self):
    """MultiTokenPredictionLayer and MaxTextMTPForCausalLM run end-to-end through an unmocked Qwen3_5DecoderLayer."""
    cfg = _make_dummy_cfg()
    cfg.attention = "dot_product"
    cfg.max_target_length = 8
    cfg.max_prefill_predict_length = 4
    cfg.max_position_embeddings = 16
    dim = cfg.emb_dim

    # 1. Direct MultiTokenPredictionLayer.__call__ with unmocked Qwen3_5DecoderLayer.
    with self.mesh, logical_axis_rules(cfg.logical_axis_rules):
      mtp_layer = multi_token_prediction.MultiTokenPredictionLayer(
          config=cfg,
          mesh=self.mesh,
          layer_number=1,
          transformer_layer_module=qwen3_5.Qwen3_5ScannableBlock,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          quant=None,
          rngs=self.rngs,
      )
      out_hidden, out_kv = mtp_layer(
          prev_hidden_state=jnp.ones((1, 1, dim), dtype=jnp.float32) * 0.5,
          target_token_embedding=jnp.ones((1, 1, dim), dtype=jnp.float32) * 0.25,
          position_ids=jnp.array([[0]], dtype=jnp.int32),
          decoder_segment_ids=None,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          return_kv_cache=True,
      )
    self.assertEqual(out_hidden.shape, (1, 1, dim))
    self.assertTrue(np.all(np.isfinite(np.asarray(out_hidden))))
    self.assertIsNone(out_kv)

    # 2. Standalone MaxTextMTPForCausalLM.__call__ + compute_logits with unmocked Qwen3_5DecoderLayer.
    vllm_config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model="", trust_remote_code=True),
        load_config=types.SimpleNamespace(load_format="dummy"),
        additional_config={},
    )
    with mock.patch.object(mtp, "generate_maxtext_config", return_value=cfg):
      draft_model = mtp.MaxTextMTPForCausalLM(vllm_config, jax.random.key(4), self.mesh)
      draft_model.load_weights(jax.random.key(5))

    target_state = {
        "model": {
            "token_embedder": {"embedding": nnx.Param(jnp.ones((cfg.vocab_size, dim), dtype=jnp.float32) * 0.1)},
            "decoder": {"logits_dense": {"kernel": nnx.Param(jnp.ones((dim, cfg.vocab_size), dtype=jnp.float32) * 0.1)}},
        }
    }
    draft_gd, draft_state = nnx.split(draft_model)
    draft_model.bind_target_weights(draft_state, target_state)
    bound_draft = nnx.merge(draft_gd, draft_state)

    cache_before = [np.array(leaf) for leaf in jax.tree_util.tree_leaves(nnx.state(bound_draft.mtp_layer, nnx.Cache))]
    new_kv_caches, normed_hidden, residual_list, aux = bound_draft(
        kv_caches=[jnp.zeros((1, 4, 2, cfg.head_dim), dtype=jnp.float32)],
        input_ids=jnp.array([3], dtype=jnp.int32),
        hidden_states=jnp.ones((1, dim), dtype=jnp.float32) * 0.5,
        attention_metadata=types.SimpleNamespace(input_positions=jnp.array([0], dtype=jnp.int32)),
        _layer_name_to_kvcache_index={"draft_layer.0": 0},
    )
    cache_after = [np.array(leaf) for leaf in jax.tree_util.tree_leaves(nnx.state(bound_draft.mtp_layer, nnx.Cache))]
    self.assertEqual(len(new_kv_caches), 1)
    self.assertEqual(normed_hidden.shape, (1, dim))
    self.assertTrue(np.all(np.isfinite(np.asarray(normed_hidden))))
    np.testing.assert_allclose(np.asarray(residual_list[0]), np.asarray(normed_hidden))
    self.assertIsNone(aux)
    # Unmocked autoregressive dot_product attention updates its internal KV cache on step 0.
    self.assertTrue(cache_after)
    self.assertTrue(any(not np.allclose(b, a) for b, a in zip(cache_before, cache_after)))

    logits = bound_draft.compute_logits(normed_hidden)
    self.assertEqual(logits.shape, (1, cfg.vocab_size))
    self.assertTrue(np.all(np.isfinite(np.asarray(logits))))

  def test_load_mtp_block_from_hf_with_padding_and_moe_fusion(self):
    """load_mtp_block_from_hf zero-pads wo (not repeats) under vLLM logical_axis_rules, repeats KV heads, and fuses wi."""
    cfg = _make_dummy_cfg()
    cfg.base_num_kv_heads = 4
    cfg.num_kv_heads = 4
    # Use 8 -> 16 (exact 2x) so any regression to jnp.repeat on mlp_moe would silently duplicate wo instead of zero-padding.
    cfg.base_moe_mlp_dim = 8
    cfg.moe_mlp_dim = 8
    cfg.padded_base_moe_mlp_dim = 16
    cfg.prefuse_moe_weights = True
    vllm_rules = [
        ("embed", "model"),
        ("kv_heads", "model"),
        ("heads", "model"),
        ("mlp_moe", ("attn_dp", "model")),
        ("mlp", "model"),
        ("exp", "expert"),
    ]
    cfg.logical_axis_rules = vllm_rules

    class _ModelWithMTP(nnx.Module):

      def __init__(self, c, m, r):
        self.mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
            config=c,
            mesh=m,
            transformer_layer_module=qwen3_5.Qwen3_5ScannableBlock,
            decoder=types.SimpleNamespace(model_mode=MODEL_MODE_AUTOREGRESSIVE, quant=None),
            rngs=r,
        )

    with self.mesh, logical_axis_rules(vllm_rules):
      model = _ModelWithMTP(cfg, self.mesh, self.rngs)

    emb = cfg.emb_dim  # 32
    n_q = cfg.base_num_query_heads  # 4
    hf_n_kv = 2
    head_dim = cfg.head_dim  # 8
    hf_moe_mlp = 8
    n_exp = cfg.num_experts  # 4

    gate_up = np.concatenate(
        [
            np.stack([np.full((hf_moe_mlp, emb), float(e + 1), dtype=np.float32) for e in range(n_exp)], axis=0),
            np.stack([np.full((hf_moe_mlp, emb), float((e + 1) * 10), dtype=np.float32) for e in range(n_exp)], axis=0),
        ],
        axis=1,
    )
    down = np.stack([np.full((emb, hf_moe_mlp), float(e + 1), dtype=np.float32) for e in range(n_exp)], axis=0)

    tensors = {
        "mtp.pre_fc_norm_embedding.weight": np.full((emb,), 1.5, dtype=np.float32),
        "mtp.pre_fc_norm_hidden.weight": np.full((emb,), 2.5, dtype=np.float32),
        "mtp.fc.weight": np.full((emb, 2 * emb), 0.125, dtype=np.float32),
        "mtp.norm.weight": np.full((emb,), 3.5, dtype=np.float32),
        "mtp.layers.0.input_layernorm.weight": np.full((emb,), 0.5, dtype=np.float32),
        "mtp.layers.0.post_attention_layernorm.weight": np.full((emb,), 0.75, dtype=np.float32),
        "mtp.layers.0.self_attn.q_proj.weight": np.ones((n_q * 2 * head_dim, emb), dtype=np.float32),
        "mtp.layers.0.self_attn.k_proj.weight": np.arange(hf_n_kv * head_dim * emb, dtype=np.float32).reshape(
            hf_n_kv * head_dim, emb
        ),
        "mtp.layers.0.self_attn.v_proj.weight": np.ones((hf_n_kv * head_dim, emb), dtype=np.float32) * 2.0,
        "mtp.layers.0.self_attn.o_proj.weight": np.ones((emb, n_q * head_dim), dtype=np.float32) * 0.5,
        "mtp.layers.0.self_attn.q_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "mtp.layers.0.self_attn.k_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "mtp.layers.0.mlp.gate.weight": np.ones((n_exp, emb), dtype=np.float32) * 0.25,
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": np.ones((hf_moe_mlp, emb), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": np.ones((hf_moe_mlp, emb), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": np.ones((emb, hf_moe_mlp), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert_gate.weight": np.ones((1, emb), dtype=np.float32),
        "mtp.layers.0.mlp.experts.gate_up_proj": gate_up,
        "mtp.layers.0.mlp.experts.down_proj": down,
    }

    hf_cfg = {
        "text_config": {
            "hidden_size": emb,
            "num_hidden_layers": 4,
            "num_attention_heads": n_q,
            "num_key_value_heads": hf_n_kv,
            "head_dim": head_dim,
            "num_experts": n_exp,
            "moe_intermediate_size": hf_moe_mlp,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
        }
    }

    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(tensors, str(Path(tmpdir) / "model.safetensors"))
      with self.mesh, logical_axis_rules(vllm_rules):
        ok = mtp.load_mtp_block_from_hf(model, cfg, self.mesh, tmpdir, hf_config_dict=hf_cfg)
      self.assertTrue(ok)

    lyr = model.mtp_block.mtp_layer_1
    np.testing.assert_allclose(lyr.embedding_norm.scale.value, 1.5)
    np.testing.assert_allclose(lyr.final_norm.scale.value, 3.5)
    tl = lyr.transformer_layer
    # KV heads repeated from 2 -> 4: [h0, h0, h1, h1]
    k_val = np.asarray(tl.attention.attention.key.kernel.value)
    self.assertEqual(k_val.shape, (emb, 4, head_dim))
    np.testing.assert_allclose(k_val[:, 0, :], k_val[:, 1, :])
    np.testing.assert_allclose(k_val[:, 2, :], k_val[:, 3, :])
    # MoE wi fused and zero-padded from 8 -> 16 per half (total 32)
    wi_val = np.asarray(tl.mlp.routed_experts.wi.value)
    self.assertEqual(wi_val.shape, (n_exp, emb, 32))
    np.testing.assert_allclose(wi_val[0, :, :8], 1.0)
    np.testing.assert_allclose(wi_val[0, :, 8:16], 0.0)
    np.testing.assert_allclose(wi_val[0, :, 16:24], 10.0)
    np.testing.assert_allclose(wi_val[0, :, 24:32], 0.0)
    # MoE wo MUST be zero-padded along axis 1 (mlp_moe) from 8 -> 16, NOT duplicated!
    wo_val = np.asarray(tl.mlp.routed_experts.wo.value)
    self.assertEqual(wo_val.shape, (n_exp, 16, emb))
    np.testing.assert_allclose(wo_val[0, :8, :], 1.0)
    np.testing.assert_allclose(wo_val[0, 8:16, :], 0.0)

    # Also verify single-file remote HF Hub repo path with hf_config_dict=None:
    # must download config.json to recover true num_key_value_heads=2 (not padded base_num_kv_heads=4).
    from maxtext.checkpoint_conversion import to_maxtext  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as tmpdir:
      sf_path = str(Path(tmpdir) / "model.safetensors")
      cfg_path = str(Path(tmpdir) / "config.json")
      save_file(tensors, sf_path)
      Path(cfg_path).write_text(json.dumps(hf_cfg), encoding="utf-8")
      fake_loader = types.SimpleNamespace(
          shard_map={None: "model.safetensors"},
          revision=None,
          _local_shard_paths={},
          get_tensor=lambda k: tensors[k],
      )

      def _fake_hub_download(repo_id, filename, **kwargs):
        del repo_id, kwargs
        return cfg_path if filename == "config.json" else sf_path

      with (
          mock.patch.object(to_maxtext, "LazyHFLoader", return_value=fake_loader),
          mock.patch("huggingface_hub.hf_hub_download", side_effect=_fake_hub_download) as mock_dl,
      ):
        with self.mesh, logical_axis_rules(vllm_rules):
          self.assertTrue(mtp.load_mtp_block_from_hf(model, cfg, self.mesh, "org/single-file-mtp"))
      downloaded_files = [call.kwargs["filename"] for call in mock_dl.call_args_list]
      self.assertEqual(downloaded_files, ["config.json", "model.safetensors"])

    # Verify per-expert HF fallback (experts.{e}.gate_proj/up_proj/down_proj.weight instead of fused 3D tensors).
    per_expert_tensors = {
        k: v
        for k, v in tensors.items()
        if k not in ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
    }
    for e in range(n_exp):
      per_expert_tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"] = gate_up[e, :hf_moe_mlp, :]
      per_expert_tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"] = gate_up[e, hf_moe_mlp:, :]
      per_expert_tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"] = down[e]
    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(per_expert_tensors, str(Path(tmpdir) / "model.safetensors"))
      with self.mesh, logical_axis_rules(vllm_rules):
        self.assertTrue(mtp.load_mtp_block_from_hf(model, cfg, self.mesh, tmpdir, hf_config_dict=hf_cfg))
      np.testing.assert_allclose(
          np.asarray(model.mtp_block.mtp_layer_1.transformer_layer.mlp.routed_experts.wi.value), wi_val
      )
      np.testing.assert_allclose(
          np.asarray(model.mtp_block.mtp_layer_1.transformer_layer.mlp.routed_experts.wo.value), wo_val
      )

    # Verify _collect_missing_leaves raises ValueError when a required MTP leaf is left unpopulated.
    orig_mapping_fn = param_mapping.QWEN3_5_MAXTEXT_TO_HF_PARAM_MAPPING

    def _omitting_mapping_fn(*args, **kwargs):
      mapping = dict(orig_mapping_fn(*args, **kwargs))
      mapping.pop("params-mtp_block-mtp_layer_1-mtp_1_final_norm-scale", None)
      return mapping

    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(tensors, str(Path(tmpdir) / "model.safetensors"))
      with (
          mock.patch.dict(param_mapping.PARAM_MAPPING, {cfg.model_name: _omitting_mapping_fn}),
          self.mesh,
          logical_axis_rules(vllm_rules),
      ):
        with self.assertRaisesRegex(ValueError, "unpopulated"):
          mtp.load_mtp_block_from_hf(model, cfg, self.mesh, tmpdir, hf_config_dict=hf_cfg)

    # On multi-device hosts (>=4), run end-to-end load_mtp_block_from_hf across TP+EP shards (n_shards > 1).
    if jax.device_count() >= 4:
      from maxtext.utils import maxtext_utils_nnx, sharding  # pylint: disable=import-outside-toplevel

      multi_cfg = _make_dummy_cfg()
      multi_cfg.attention = "vllm_rpa"
      multi_cfg.base_num_kv_heads = 4
      multi_cfg.num_kv_heads = 4
      multi_cfg.base_moe_mlp_dim = 8
      multi_cfg.moe_mlp_dim = 8
      multi_cfg.padded_base_moe_mlp_dim = 16
      multi_cfg.prefuse_moe_weights = True
      multi_cfg.logical_axis_rules = vllm_rules
      multi_mesh = Mesh(np.array(jax.devices()[:4]).reshape((1, 1, 2, 2)), ("data", "attn_dp", "expert", "model"))

      def _make_multi():
        return _ModelWithMTP(multi_cfg, multi_mesh, nnx.Rngs(params=0, dropout=1, gating=2))

      with multi_mesh, logical_axis_rules(vllm_rules):
        abs_multi = nnx.eval_shape(_make_multi)
        multi_gd, abs_multi_state = nnx.split(abs_multi)
        multi_named_sharding = sharding.nnx_construct_named_sharding(abs_multi_state, multi_mesh)
        abstract_multi_state = jax.tree.map(
            lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
            abs_multi_state,
            multi_named_sharding,
        )
        abstract_multi = nnx.merge(multi_gd, abstract_multi_state)
        multi_model = maxtext_utils_nnx.create_nnx_sharded_model(abstract_multi, _make_multi, mesh=multi_mesh)
      with tempfile.TemporaryDirectory() as tmpdir:
        save_file(tensors, str(Path(tmpdir) / "model.safetensors"))
        with multi_mesh, logical_axis_rules(vllm_rules):
          self.assertTrue(mtp.load_mtp_block_from_hf(multi_model, multi_cfg, multi_mesh, tmpdir, hf_config_dict=hf_cfg))
      multi_tl = multi_model.mtp_block.mtp_layer_1.transformer_layer
      self.assertEqual(
          multi_tl.mlp.routed_experts.wi.value.sharding.spec,
          jax.sharding.PartitionSpec("expert", None, "model"),
      )
      multi_k = np.asarray(multi_tl.attention.attention.key.kernel.value)
      self.assertEqual(multi_k.shape, (emb, 4, head_dim))
      np.testing.assert_allclose(multi_k[:, 0, :], multi_k[:, 1, :])
      np.testing.assert_allclose(multi_k[:, 2, :], multi_k[:, 3, :])
      # Per-shard (model=2) MoE wi: each shard holds 4 real + 4 zero pad for gate and up halves.
      multi_wi = np.asarray(multi_tl.mlp.routed_experts.wi.value)
      self.assertEqual(multi_wi.shape, (n_exp, emb, 32))
      np.testing.assert_allclose(multi_wi[0, :, 0:4], 1.0)
      np.testing.assert_allclose(multi_wi[0, :, 4:8], 0.0)
      np.testing.assert_allclose(multi_wi[0, :, 8:12], 1.0)
      np.testing.assert_allclose(multi_wi[0, :, 12:16], 0.0)
      np.testing.assert_allclose(multi_wi[0, :, 16:20], 10.0)
      np.testing.assert_allclose(multi_wi[0, :, 20:24], 0.0)
      np.testing.assert_allclose(multi_wi[0, :, 24:28], 10.0)
      np.testing.assert_allclose(multi_wi[0, :, 28:32], 0.0)
      multi_wo = np.asarray(multi_tl.mlp.routed_experts.wo.value)
      self.assertEqual(multi_wo.shape, (n_exp, 16, emb))
      np.testing.assert_allclose(multi_wo[0, 0:4, :], 1.0)
      np.testing.assert_allclose(multi_wo[0, 4:8, :], 0.0)
      np.testing.assert_allclose(multi_wo[0, 8:12, :], 1.0)
      np.testing.assert_allclose(multi_wo[0, 12:16, :], 0.0)

  def test_fp8_mtp_projection_quantized_and_unquantized_and_edge_cases(self):
    """Verifies FP8 mtp_projection unquantized/quantized modes, KV scale padding, missing scale errors, and EP fallback."""
    # 1. Unquantized mtp_projection (Qwen3.5 FP8 default) keeps projection_layer in cfg.dtype with no kernel_scale.
    cfg_unquant = _make_dummy_cfg()
    cfg_unquant.dtype = jnp.bfloat16
    cfg_unquant.weight_dtype = "float8_e4m3fn"
    cfg_unquant.weight_block_size = 8
    cfg_unquant.unquantized_modules = ["norm", "gate", "shared_expert_gate", "mtp_projection"]
    lyr_unquant = multi_token_prediction.MultiTokenPredictionLayer(
        config=cfg_unquant,
        mesh=self.mesh,
        layer_number=1,
        transformer_layer_module=qwen3_5.Qwen3_5ScannableBlock,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        quant=None,
        rngs=nnx.Rngs(params=0, dropout=1, gating=2),
    )
    self.assertEqual(lyr_unquant.projection_layer.kernel.value.dtype, jnp.bfloat16)
    self.assertIsNone(lyr_unquant.projection_layer.kernel_scale)

    # 2. Quantized mtp_projection allocates FP8 kernel + block-wise kernel_scale (not scalar 1.0) and loads KV/MoE scales.
    cfg_quant = _make_dummy_cfg()
    cfg_quant.dtype = jnp.bfloat16
    cfg_quant.weight_dtype = "float8_e4m3fn"
    cfg_quant.weight_block_size = 8
    cfg_quant.base_num_kv_heads = 4
    cfg_quant.num_kv_heads = 4
    cfg_quant.base_moe_mlp_dim = 16
    cfg_quant.moe_mlp_dim = 16
    cfg_quant.padded_base_moe_mlp_dim = 16
    cfg_quant.unquantized_modules = ["norm", "gate", "shared_expert_gate"]

    class _FP8ModelWithMTP(nnx.Module):

      def __init__(self, c, m, r):
        self.mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
            config=c,
            mesh=m,
            transformer_layer_module=qwen3_5.Qwen3_5ScannableBlock,
            decoder=types.SimpleNamespace(model_mode=MODEL_MODE_AUTOREGRESSIVE, quant=None),
            rngs=r,
        )

    with self.mesh:
      fp8_model = _FP8ModelWithMTP(cfg_quant, self.mesh, nnx.Rngs(params=0, dropout=1, gating=2))
    proj = fp8_model.mtp_block.mtp_layer_1.projection_layer
    self.assertEqual(proj.kernel.value.dtype, jnp.float8_e4m3fn)
    self.assertIsNotNone(proj.kernel_scale)
    self.assertEqual(proj.kernel_scale.value.shape, (2 * cfg_quant.emb_dim // 8, cfg_quant.emb_dim // 8))

    emb, n_q, hf_n_kv, head_dim, moe_dim, n_exp, bs = 32, 4, 2, 8, 16, 4, 8
    fp8_tensors = {
        "mtp.pre_fc_norm_embedding.weight": np.ones((emb,), dtype=np.float32),
        "mtp.pre_fc_norm_hidden.weight": np.ones((emb,), dtype=np.float32),
        "mtp.fc.weight": np.ones((emb, 2 * emb), dtype=np.float32),
        "mtp.fc.weight_scale_inv": np.full((emb // bs, 2 * emb // bs), 2.5, dtype=np.float32),
        "mtp.norm.weight": np.ones((emb,), dtype=np.float32),
        "mtp.layers.0.input_layernorm.weight": np.ones((emb,), dtype=np.float32),
        "mtp.layers.0.post_attention_layernorm.weight": np.ones((emb,), dtype=np.float32),
        "mtp.layers.0.self_attn.q_proj.weight": np.ones((n_q * 2 * head_dim, emb), dtype=np.float32),
        "mtp.layers.0.self_attn.q_proj.weight_scale_inv": np.ones(
            (n_q * 2 * head_dim // bs, emb // bs), dtype=np.float32
        ),
        "mtp.layers.0.self_attn.k_proj.weight": np.ones((hf_n_kv * head_dim, emb), dtype=np.float32),
        "mtp.layers.0.self_attn.k_proj.weight_scale_inv": np.arange(
            hf_n_kv * (head_dim // bs) * (emb // bs), dtype=np.float32
        ).reshape(hf_n_kv * (head_dim // bs), emb // bs),
        "mtp.layers.0.self_attn.v_proj.weight": np.ones((hf_n_kv * head_dim, emb), dtype=np.float32),
        "mtp.layers.0.self_attn.v_proj.weight_scale_inv": np.ones(
            (hf_n_kv * (head_dim // bs), emb // bs), dtype=np.float32
        ),
        "mtp.layers.0.self_attn.o_proj.weight": np.ones((emb, n_q * head_dim), dtype=np.float32),
        "mtp.layers.0.self_attn.o_proj.weight_scale_inv": np.ones((emb // bs, n_q * head_dim // bs), dtype=np.float32),
        "mtp.layers.0.self_attn.q_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "mtp.layers.0.self_attn.k_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "mtp.layers.0.mlp.gate.weight": np.ones((n_exp, emb), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": np.ones((moe_dim, emb), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight_scale_inv": np.ones(
            (moe_dim // bs, emb // bs), dtype=np.float32
        ),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": np.ones((moe_dim, emb), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.up_proj.weight_scale_inv": np.ones((moe_dim // bs, emb // bs), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": np.ones((emb, moe_dim), dtype=np.float32),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight_scale_inv": np.ones(
            (emb // bs, moe_dim // bs), dtype=np.float32
        ),
        "mtp.layers.0.mlp.shared_expert_gate.weight": np.ones((1, emb), dtype=np.float32),
    }
    for e in range(n_exp):
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"] = np.ones((moe_dim, emb), dtype=np.float32)
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight_scale_inv"] = np.ones(
          (moe_dim // bs, emb // bs), dtype=np.float32
      )
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"] = np.ones((moe_dim, emb), dtype=np.float32)
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight_scale_inv"] = np.ones(
          (moe_dim // bs, emb // bs), dtype=np.float32
      )
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"] = np.ones((emb, moe_dim), dtype=np.float32)
      fp8_tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight_scale_inv"] = np.ones(
          (emb // bs, moe_dim // bs), dtype=np.float32
      )

    hf_cfg = {
        "text_config": {
            "hidden_size": emb,
            "num_hidden_layers": 4,
            "num_attention_heads": n_q,
            "num_key_value_heads": hf_n_kv,
            "head_dim": head_dim,
            "num_experts": n_exp,
            "moe_intermediate_size": moe_dim,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
        }
    }

    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(fp8_tensors, str(Path(tmpdir) / "model.safetensors"))
      ok = mtp.load_mtp_block_from_hf(fp8_model, cfg_quant, self.mesh, tmpdir, hf_config_dict=hf_cfg)
      self.assertTrue(ok)

    # Verify quantized projection_layer scale loaded and KV scale repeated from 2 -> 4 heads.
    np.testing.assert_allclose(np.asarray(proj.kernel_scale.value, dtype=np.float32), 2.5)
    k_scale = np.asarray(fp8_model.mtp_block.mtp_layer_1.transformer_layer.attention.attention.key.kernel_scale.value)
    self.assertEqual(k_scale.shape, (emb // bs, 4, head_dim // bs))
    np.testing.assert_allclose(k_scale[:, 0, :], k_scale[:, 1, :])
    np.testing.assert_allclose(k_scale[:, 2, :], k_scale[:, 3, :])

    # 3. Missing per-expert FP8 scale must raise KeyError (never silently load down_proj).
    missing_scale_tensors = {
        k: v for k, v in fp8_tensors.items() if not k.endswith(".gate_proj.weight_scale_inv") or "shared_expert" in k
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(missing_scale_tensors, str(Path(tmpdir) / "model.safetensors"))
      with self.assertRaises(KeyError):
        mtp.load_mtp_block_from_hf(fp8_model, cfg_quant, self.mesh, tmpdir, hf_config_dict=hf_cfg)

    # 4. Multi-host EP fallback to replicated sharding fetches missing experts rather than raising KeyError.
    orig_evenly_shardable = mtp.model_creation_utils._stored_shape_evenly_shardable  # pylint: disable=protected-access
    call_counter = {"n": 0}
    dev = jax.devices()[0]
    ep_half_sharding = mock.MagicMock()
    # First call (unpadded_shape) reports only experts [0, 1] as host-local; second call triggers replicated fallback.
    ep_half_sharding.addressable_devices_indices_map.return_value = {
        dev: (slice(0, 2), slice(None), slice(None)),
    }

    class _ShardingProxy:
      """Proxy returning a fake EP sharding on first access, then the real array sharding."""

      def __init__(self, arr, fake_sharding):
        self._arr = arr
        self._fake_sharding = fake_sharding
        self._used_fake = False

      @property
      def sharding(self):
        if not self._used_fake:
          self._used_fake = True
          return self._fake_sharding
        return self._arr.sharding

      def __getattr__(self, name):
        return getattr(self._arr, name)

    def _flip_on_second_check(target_arr, shape):
      if isinstance(target_arr, _ShardingProxy):
        call_counter["n"] += 1
        return call_counter["n"] == 1
      return orig_evenly_shardable(target_arr, shape)

    # Wrap wi_0_scale's sharding so initial lookup uses ep_half_sharding, then falls back to replicated (all 4 experts).
    wi_0_scale_var = fp8_model.mtp_block.mtp_layer_1.transformer_layer.mlp.routed_experts.wi_0_scale
    orig_val = wi_0_scale_var[...]

    with (
        tempfile.TemporaryDirectory() as tmpdir,
        mock.patch.object(mtp.model_creation_utils, "_stored_shape_evenly_shardable", side_effect=_flip_on_second_check),
        mock.patch.object(
            mtp.nnx,
            "state",
            wraps=mtp.nnx.state,
        ),
    ):
      save_file(fp8_tensors, str(Path(tmpdir) / "model.safetensors"))
      orig_to_dict_val = type(wi_0_scale_var).get_value

      def _patched_get_value(var):
        val = orig_to_dict_val(var)
        if var is wi_0_scale_var:
          return _ShardingProxy(orig_val, ep_half_sharding)
        return val

      with mock.patch.object(type(wi_0_scale_var), "get_value", _patched_get_value):
        ok = mtp.load_mtp_block_from_hf(fp8_model, cfg_quant, self.mesh, tmpdir, hf_config_dict=hf_cfg)
      self.assertTrue(ok)
      self.assertGreaterEqual(call_counter["n"], 2)

    # 5. FP8 + prefuse_moe_weights=True + padded MoE dim fuses wi_0_scale/wi_1_scale into wi_scale (not left at 1.0).
    cfg_prefused = _make_dummy_cfg()
    cfg_prefused.dtype = jnp.bfloat16
    cfg_prefused.weight_dtype = "float8_e4m3fn"
    cfg_prefused.weight_block_size = bs
    cfg_prefused.base_num_kv_heads = 4
    cfg_prefused.num_kv_heads = 4
    cfg_prefused.base_moe_mlp_dim = moe_dim
    cfg_prefused.moe_mlp_dim = moe_dim
    cfg_prefused.padded_base_moe_mlp_dim = moe_dim * 2  # 16 -> 32 (2 -> 4 scale blocks per half, 8 fused)
    cfg_prefused.prefuse_moe_weights = True
    cfg_prefused.unquantized_modules = ["norm", "gate", "shared_expert_gate", "mtp_projection"]
    vllm_rules = [
        ("embed", "model"),
        ("kv_heads", "model"),
        ("heads", "model"),
        ("mlp_moe", ("attn_dp", "model")),
        ("mlp", "model"),
        ("exp", "expert"),
    ]
    cfg_prefused.logical_axis_rules = vllm_rules

    prefused_tensors = dict(fp8_tensors)
    for e in range(n_exp):
      prefused_tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight_scale_inv"] = np.full(
          (moe_dim // bs, emb // bs), float(2 + e), dtype=np.float32
      )
      prefused_tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight_scale_inv"] = np.full(
          (moe_dim // bs, emb // bs), float(10 + e), dtype=np.float32
      )
      prefused_tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight_scale_inv"] = np.full(
          (emb // bs, moe_dim // bs), float(20 + e), dtype=np.float32
      )

    with self.mesh, logical_axis_rules(vllm_rules):
      fp8_prefused_model = _FP8ModelWithMTP(cfg_prefused, self.mesh, nnx.Rngs(params=0, dropout=1, gating=2))
    routed = fp8_prefused_model.mtp_block.mtp_layer_1.transformer_layer.mlp.routed_experts
    self.assertIsNotNone(routed.wi_scale)
    self.assertIsNone(routed.wi_0_scale)
    self.assertIsNone(routed.wi_1_scale)

    with tempfile.TemporaryDirectory() as tmpdir:
      save_file(prefused_tensors, str(Path(tmpdir) / "model.safetensors"))
      with self.mesh, logical_axis_rules(vllm_rules):
        ok = mtp.load_mtp_block_from_hf(fp8_prefused_model, cfg_prefused, self.mesh, tmpdir, hf_config_dict=hf_cfg)
      self.assertTrue(ok)

    wi_scale_val = np.asarray(routed.wi_scale[...], dtype=np.float32)
    self.assertEqual(wi_scale_val.shape, (n_exp, emb // bs, 8))
    np.testing.assert_allclose(wi_scale_val[0, :, :2], 2.0)
    np.testing.assert_allclose(wi_scale_val[0, :, 2:4], 0.0)
    np.testing.assert_allclose(wi_scale_val[0, :, 4:6], 10.0)
    np.testing.assert_allclose(wi_scale_val[0, :, 6:8], 0.0)
    np.testing.assert_allclose(wi_scale_val[3, :, :2], 5.0)
    np.testing.assert_allclose(wi_scale_val[3, :, 4:6], 13.0)
    wo_scale_val = np.asarray(routed.wo_scale[...], dtype=np.float32)
    self.assertEqual(wo_scale_val.shape, (n_exp, 4, emb // bs))
    np.testing.assert_allclose(wo_scale_val[0, :2, :], 20.0)
    np.testing.assert_allclose(wo_scale_val[0, 2:4, :], 0.0)

  def test_fp8_moe_scale_fusion_and_wo_alignment_multi_shard(self):
    """Multi-shard TP/EP wi_scale fusion, wo_scale alignment, and 1D/misaligned scale error checks."""
    from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel

    P = jax.sharding.PartitionSpec
    cfg_vllm = types.SimpleNamespace(attention="vllm_rpa")

    # 1. TP=8 with 4 unpadded scale blocks padded to 16 per half (2 blocks/shard, e.g. qwen3.5-35b-a3b-fp8).
    tp8_mesh = jax.sharding.AbstractMesh((1, 8), ("expert", "model"))
    tp8_wi_sharding = jax.sharding.NamedSharding(tp8_mesh, P("expert", None, "model"))
    wi_0_scale = jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32), (2, 2, 4))
    wi_1_scale = jnp.broadcast_to(jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32), (2, 2, 4))
    model_tp8 = {"wi_scale": jax.ShapeDtypeStruct((2, 2, 32), jnp.float32, sharding=tp8_wi_sharding)}
    fused_tp8 = model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
        {"wi_0_scale": wi_0_scale, "wi_1_scale": wi_1_scale}, model_tp8, cfg_vllm
    )
    # Each shard s gets [s_{s//2}, 0, u_{s//2}, 0]: shards 0..1 share s0/u0, 2..3 share s1/u1, etc.
    expected_tp8 = np.array(
        [
            1.0,
            0.0,
            10.0,
            0.0,
            1.0,
            0.0,
            10.0,
            0.0,
            2.0,
            0.0,
            20.0,
            0.0,
            2.0,
            0.0,
            20.0,
            0.0,
            3.0,
            0.0,
            30.0,
            0.0,
            3.0,
            0.0,
            30.0,
            0.0,
            4.0,
            0.0,
            40.0,
            0.0,
            4.0,
            0.0,
            40.0,
            0.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(fused_tp8["wi_scale"])[0, 0], expected_tp8)

    # 2. Hybrid EP+TP concatenated [gate | up] layout with out_blocks=4 < n_shards=8 -> 16 per half.
    replicated_1dev = jax.sharding.NamedSharding(self.mesh, P())
    fused_ep = model_creation_utils._concat_halves_padded_per_shard(  # pylint: disable=protected-access
        wi_0_scale, wi_1_scale, n_shards=8, half_dim=16, out_sharding=replicated_1dev
    )
    expected_ep = np.array(
        [
            1.0,
            0.0,
            1.0,
            0.0,
            2.0,
            0.0,
            2.0,
            0.0,
            3.0,
            0.0,
            3.0,
            0.0,
            4.0,
            0.0,
            4.0,
            0.0,
            10.0,
            0.0,
            10.0,
            0.0,
            20.0,
            0.0,
            20.0,
            0.0,
            30.0,
            0.0,
            30.0,
            0.0,
            40.0,
            0.0,
            40.0,
            0.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(fused_ep)[0, 0], expected_ep)

    # 3. Replicated wo_scale (out_blocks=4 -> 16 across TP=8) aligns per-shard to match per-shard padded wo.
    tp8_wo_sharding = jax.sharding.NamedSharding(tp8_mesh, P("expert", "model", None))
    wo_scale = jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)[None, :, None], (2, 4, 2))
    padded_wo_scale = model_creation_utils._zero_pad_axis(  # pylint: disable=protected-access
        wo_scale, axis=1, extra=12, target_sharding=tp8_wo_sharding
    )
    expected_wo = np.array(
        [1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 2.0, 0.0, 3.0, 0.0, 3.0, 0.0, 4.0, 0.0, 4.0, 0.0],
        dtype=np.float32,
    )
    np.testing.assert_allclose(np.asarray(padded_wo_scale)[0, :, 0], expected_wo)

    # 4. 1D per-expert wi_scale (weight_block_size=None) and misaligned out_blocks must raise ValueError.
    with self.assertRaisesRegex(ValueError, "per-expert wi_scale"):
      model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
          {"wi_0_scale": jnp.ones((4,), dtype=jnp.float32), "wi_1_scale": jnp.ones((4,), dtype=jnp.float32)},
          {"wi_scale": jax.ShapeDtypeStruct((4,), jnp.float32)},
          cfg_vllm,
      )
    with self.assertRaisesRegex(ValueError, "Cannot align MoE axis"):
      model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
          {"wi_0_scale": jnp.ones((2, 2, 3), dtype=jnp.float32), "wi_1_scale": jnp.ones((2, 2, 3), dtype=jnp.float32)},
          model_tp8,
          cfg_vllm,
      )
    with self.assertRaisesRegex(ValueError, "Cannot align unsharded axis"):
      model_creation_utils._zero_pad_axis(  # pylint: disable=protected-access
          jnp.ones((2, 3, 2), dtype=jnp.float32), axis=1, extra=13, target_sharding=tp8_wo_sharding
      )

    # 4b. _adjust_target_for_moe_fusion splits 3D wi_scale into wi_0_scale/wi_1_scale and rejects 1D wi_scale.
    meta_unfused = {"wi_0": object(), "wi_1": object(), "wi_0_scale": object(), "wi_1_scale": object()}
    target_pure = {
        "wi": jax.ShapeDtypeStruct((2, 16, 32), jnp.float8_e4m3fn, sharding=tp8_wi_sharding),
        "wi_scale": jax.ShapeDtypeStruct((2, 2, 16), jnp.float32, sharding=tp8_wi_sharding),
    }
    adj_pure = model_creation_utils._adjust_target_for_moe_fusion(  # pylint: disable=protected-access
        target_pure, meta_unfused, is_nnx=False
    )
    self.assertEqual(adj_pure["wi_0"].shape, (2, 16, 16))
    self.assertEqual(adj_pure["wi_1"].shape, (2, 16, 16))
    self.assertEqual(adj_pure["wi_0_scale"].shape, (2, 2, 8))
    self.assertEqual(adj_pure["wi_1_scale"].shape, (2, 2, 8))
    self.assertNotIn("wi_scale", adj_pure)

    target_nnx = {
        "wi": {"value": jax.ShapeDtypeStruct((2, 16, 32), jnp.float8_e4m3fn, sharding=tp8_wi_sharding)},
        "wi_scale": {"value": jax.ShapeDtypeStruct((2, 2, 16), jnp.float32, sharding=tp8_wi_sharding)},
    }
    adj_nnx = model_creation_utils._adjust_target_for_moe_fusion(  # pylint: disable=protected-access
        target_nnx, meta_unfused, is_nnx=True, use_value_wrapper=True
    )
    self.assertEqual(adj_nnx["wi_0_scale"]["value"].shape, (2, 2, 8))
    self.assertEqual(adj_nnx["wi_1_scale"]["value"].shape, (2, 2, 8))

    with self.assertRaisesRegex(ValueError, "per-expert wi_scale"):
      model_creation_utils._adjust_target_for_moe_fusion(  # pylint: disable=protected-access
          {"wi_scale": jax.ShapeDtypeStruct((2,), jnp.float32)}, meta_unfused, is_nnx=False
      )

    # 5. On multi-device hosts (>=4), run end-to-end hybrid EP+TP fusion and alignment.
    if jax.device_count() >= 4:
      ep_mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("expert", "model"))
      ep_wi_sharding = jax.sharding.NamedSharding(ep_mesh, P("expert", None, "model"))
      ep_model = {"wi_scale": jax.device_put(jnp.zeros((2, 2, 8), dtype=jnp.float32), ep_wi_sharding)}
      ep_out = model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
          {
              "wi_0_scale": jnp.full((2, 2, 1), 3.0, dtype=jnp.float32),
              "wi_1_scale": jnp.full((2, 2, 1), 7.0, dtype=jnp.float32),
          },
          ep_model,
          cfg_vllm,
      )
      np.testing.assert_allclose(
          np.asarray(ep_out["wi_scale"])[0, 0], np.array([3.0, 0.0, 3.0, 0.0, 7.0, 0.0, 7.0, 0.0], dtype=np.float32)
      )
      ep_wo_sharding = jax.sharding.NamedSharding(ep_mesh, P("expert", "model", None))
      ep_wo_model = jax.device_put(jnp.zeros((2, 4, 2), dtype=jnp.float32), ep_wo_sharding)
      ep_wo_out = model_creation_utils._align_checkpoint_to_model_shapes(  # pylint: disable=protected-access
          jnp.full((2, 1, 2), 5.0, dtype=jnp.float32), ep_wo_model, ("exp", "mlp_moe", "embed_moe")
      )
      np.testing.assert_allclose(np.asarray(ep_wo_out)[0, :, 0], np.array([5.0, 0.0, 5.0, 0.0], dtype=np.float32))

  def test_override_draft_arch_for_maxtext_mtp_allowlist(self):
    """override_draft_arch_for_maxtext_mtp only rewrites allowlisted Qwen3.5 MTP drafts."""
    for arch in ("Qwen3_5MoeMTP", "Qwen3_5MTP"):
      draft_hf = types.SimpleNamespace(architectures=[arch])
      draft_cfg = types.SimpleNamespace(hf_config=draft_hf, _architecture=arch)
      vllm_cfg = types.SimpleNamespace(
          speculative_config=types.SimpleNamespace(method="mtp", draft_model_config=draft_cfg)
      )
      self.assertTrue(override_draft_arch_for_maxtext_mtp(vllm_cfg))
      self.assertEqual(draft_hf.architectures, ["MaxTextMTPForCausalLM"])
      self.assertEqual(getattr(draft_cfg, "_architecture"), "MaxTextMTPForCausalLM")

    for unsupported_arch in ("Qwen3NextMTP", "Gemma4MTP", "DeepseekV3MTP", "MiMoMTPModel"):
      draft_hf = types.SimpleNamespace(architectures=[unsupported_arch])
      draft_cfg = types.SimpleNamespace(hf_config=draft_hf, _architecture=unsupported_arch)
      vllm_cfg = types.SimpleNamespace(
          speculative_config=types.SimpleNamespace(method="mtp", draft_model_config=draft_cfg)
      )
      self.assertFalse(override_draft_arch_for_maxtext_mtp(vllm_cfg))
      self.assertEqual(draft_hf.architectures, [unsupported_arch])

  def test_load_mtp_block_from_hf_fails_loud_and_stages_atomically(self):
    """MTP weight loading fails loudly on missing shards/keys/dims and cleans up partial staged copies."""
    dummy_model = types.SimpleNamespace(mtp_block=object())
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaises(FileNotFoundError):
        mtp.load_mtp_block_from_hf(dummy_model, self.cfg, self.mesh, tmpdir)

      save_file({"model.layers.0.weight": np.ones((4,), dtype=np.float32)}, str(Path(tmpdir) / "model.safetensors"))
      with self.assertRaises(ValueError):
        mtp.load_mtp_block_from_hf(
            dummy_model,
            self.cfg,
            self.mesh,
            tmpdir,
            hf_config_dict={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "moe_intermediate_size": 12,
            },
        )

      # Missing required config fields must raise rather than falling back to 35B defaults.
      with self.assertRaises(ValueError):
        mtp._build_mtp_hf_text_config(types.SimpleNamespace(), None)  # pylint: disable=protected-access

      # Atomic copy must not leave a truncated file behind when the remote copy fails.
      dst = str(Path(tmpdir) / "shard.safetensors")

      class _FailingRemote:

        def copy(self, target, overwrite=False):
          del overwrite
          with open(target, "wb") as f:
            f.write(b"partial")
          raise OSError("simulated network drop")

      with self.assertRaises(OSError):
        mtp._atomic_copy(_FailingRemote(), dst)  # pylint: disable=protected-access
      self.assertFalse(os.path.exists(dst))
      self.assertEqual(os.listdir(tmpdir), ["model.safetensors"])

      # GCS staging happy path: selectively copies config.json + mtp.* shards, skips trunk shards, reuses .done.
      good_remote = Path(tmpdir) / "good_remote"
      good_remote.mkdir()
      (good_remote / "config.json").write_text(json.dumps({"hidden_size": 32}), encoding="utf-8")
      save_file({"mtp.norm.weight": np.ones((4,), dtype=np.float32)}, str(good_remote / "mtp-shard.safetensors"))
      save_file({"model.layers.0.weight": np.ones((4,), dtype=np.float32)}, str(good_remote / "trunk-shard.safetensors"))
      (good_remote / "model.safetensors.index.json").write_text(
          json.dumps(
              {
                  "weight_map": {
                      "mtp.norm.weight": "mtp-shard.safetensors",
                      "model.layers.0.weight": "trunk-shard.safetensors",
                  }
              }
          ),
          encoding="utf-8",
      )
      happy_xdg = Path(tmpdir) / "happy_xdg"
      happy_xdg.mkdir()
      with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(happy_xdg)}):
        staged_dir = Path(mtp._stage_gcs_mtp_hf_checkpoint(str(good_remote)))  # pylint: disable=protected-access
        self.assertTrue((staged_dir / ".done").is_file())
        self.assertTrue((staged_dir / "config.json").is_file())
        self.assertTrue((staged_dir / "mtp-shard.safetensors").is_file())
        self.assertFalse((staged_dir / "trunk-shard.safetensors").exists())
        # Second call reuses .done without re-copying.
        with mock.patch.object(mtp, "_atomic_copy", side_effect=AssertionError("should reuse .done")):
          self.assertEqual(mtp._stage_gcs_mtp_hf_checkpoint(str(good_remote)), str(staged_dir))  # pylint: disable=protected-access
        # Multi-shard staging skips trunk shards; allow absent non-MTP shards while still requiring MTP shards.
        from maxtext.checkpoint_conversion import to_maxtext  # pylint: disable=import-outside-toplevel

        staged_cfg = {
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "moe_intermediate_size": 16,
        }
        with (
            mock.patch.object(mtp, "_stage_gcs_mtp_hf_checkpoint", return_value=str(staged_dir)),
            mock.patch.object(to_maxtext, "LazyHFLoader", side_effect=RuntimeError("reached_loader")),
        ):
          for ckpt_arg in ("gs://bucket/multi-shard", str(staged_dir)):
            with self.assertRaisesRegex(RuntimeError, "reached_loader"):
              mtp.load_mtp_block_from_hf(dummy_model, self.cfg, self.mesh, ckpt_arg, hf_config_dict=staged_cfg)
        missing_mtp_dir = Path(tmpdir) / "missing_mtp"
        missing_mtp_dir.mkdir()
        (missing_mtp_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"mtp.norm.weight": "missing.safetensors"}}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "does not exist"):
          mtp.load_mtp_block_from_hf(dummy_model, self.cfg, self.mesh, str(missing_mtp_dir), hf_config_dict=staged_cfg)

      # GCS staging must reject shard path traversal before writing index_local or copying shards.
      for bad_shard in ("../escape.safetensors", "/tmp/abs.safetensors", "sub/../../escape.safetensors", ""):
        remote_dir = Path(tmpdir) / f"remote_{abs(hash(bad_shard))}"
        remote_dir.mkdir(exist_ok=True)
        (remote_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"mtp.norm.weight": bad_shard}}), encoding="utf-8"
        )
        cache_base = Path(tmpdir) / f"cache_{abs(hash(bad_shard))}"
        cache_base.mkdir(exist_ok=True)
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_base)}):
          with self.assertRaises(ValueError):
            mtp._stage_gcs_mtp_hf_checkpoint(str(remote_dir))  # pylint: disable=protected-access
        staged_indexes = list(cache_base.rglob("model.safetensors.index.json"))
        self.assertEqual(staged_indexes, [])

        # Local checkpoint directories must also reject shard path traversal before LazyHFLoader runs.
        with self.assertRaises(ValueError):
          mtp.load_mtp_block_from_hf(dummy_model, self.cfg, self.mesh, str(remote_dir))

      # Local symlink shard escape rejection (both indexed shard and single-file model.safetensors).
      outside_file = Path(tmpdir) / "outside_secret.safetensors"
      save_file({"mtp.norm.weight": np.ones((4,), dtype=np.float32)}, str(outside_file))
      symlink_idx_dir = Path(tmpdir) / "symlink_idx_dir"
      symlink_idx_dir.mkdir()
      os.symlink(str(outside_file), str(symlink_idx_dir / "linked.safetensors"))
      (symlink_idx_dir / "model.safetensors.index.json").write_text(
          json.dumps({"weight_map": {"mtp.norm.weight": "linked.safetensors"}}), encoding="utf-8"
      )
      with self.assertRaises(ValueError):
        mtp.load_mtp_block_from_hf(dummy_model, self.cfg, self.mesh, str(symlink_idx_dir))

      symlink_single_dir = Path(tmpdir) / "symlink_single_dir"
      symlink_single_dir.mkdir()
      os.symlink(str(outside_file), str(symlink_single_dir / "model.safetensors"))
      with self.assertRaises(ValueError):
        mtp.load_mtp_block_from_hf(
            dummy_model,
            self.cfg,
            self.mesh,
            str(symlink_single_dir),
            hf_config_dict={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "moe_intermediate_size": 16,
            },
        )

      # Private cache root must reject symlinks and any group/other permission bits (0o077, e.g. 0o750).
      symlink_base = Path(tmpdir) / "symlink_base"
      (symlink_base / "maxtext").mkdir(parents=True)
      decoy_target = Path(tmpdir) / "decoy_target"
      decoy_target.mkdir()
      os.symlink(str(decoy_target), str(symlink_base / "maxtext" / "mtp_hf"))
      with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(symlink_base)}):
        with self.assertRaises(PermissionError):
          mtp._ensure_private_cache_root()  # pylint: disable=protected-access

      bad_mode_base = Path(tmpdir) / "bad_mode_base"
      bad_root = bad_mode_base / "maxtext" / "mtp_hf"
      bad_root.mkdir(parents=True)
      os.chmod(bad_root, 0o750)
      with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(bad_mode_base)}):
        with self.assertRaises(PermissionError):
          mtp._ensure_private_cache_root()  # pylint: disable=protected-access

    # load_weights with load_format='auto' and no checkpoint path must raise; load_format='dummy' with path loads HF.
    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model="", trust_remote_code=True),
        load_config=types.SimpleNamespace(load_format="auto"),
        additional_config={},
    )
    with mock.patch.object(mtp, "generate_maxtext_config", return_value=self.cfg):
      draft_model = mtp.MaxTextMTPForCausalLM(vllm_cfg, jax.random.key(1), self.mesh)
      with self.assertRaises(ValueError):
        draft_model.load_weights(jax.random.key(7))

    vllm_dummy_with_path = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model="/fake/hf/repo", trust_remote_code=True),
        load_config=types.SimpleNamespace(load_format="dummy"),
        additional_config={},
    )
    with (
        mock.patch.object(mtp, "generate_maxtext_config", return_value=self.cfg),
        mock.patch.object(mtp, "load_mtp_block_from_hf", return_value=True) as mock_load_hf,
    ):
      draft_with_path = mtp.MaxTextMTPForCausalLM(vllm_dummy_with_path, jax.random.key(1), self.mesh)
      draft_with_path.load_weights(jax.random.key(7))
    mock_load_hf.assert_called_once()


class RolloutFusedMlpLoadPathsTest(unittest.TestCase):
  """`rollout_fused_mlp` fuses MlpBlock wi_0/wi_1 on every rollout load path (target model and standalone MTP)."""

  def test_target_model_fuses_on_both_load_paths(self):
    # pylint: disable=protected-access
    cfg = types.SimpleNamespace(rollout_fused_mlp=True, lora=types.SimpleNamespace(enable_lora=False))
    with mock.patch.object(adapter.linears, "fuse_model_mlp_wi", return_value=2) as fuse:
      adapter.MaxTextForCausalLM._maybe_fuse_mlp_wi(types.SimpleNamespace(maxtext_config=cfg), "model")
      fuse.assert_called_once_with("model")
      cfg.lora.enable_lora = True
      with self.assertRaisesRegex(ValueError, "LoRA"):
        adapter.MaxTextForCausalLM._maybe_fuse_mlp_wi(types.SimpleNamespace(maxtext_config=cfg), "model")
      cfg.rollout_fused_mlp = False
      adapter.MaxTextForCausalLM._maybe_fuse_mlp_wi(types.SimpleNamespace(maxtext_config=cfg), "model")
      self.assertEqual(fuse.call_count, 1)
    # The `load_scanned_parameters_path` branch returns early, so it calls the step too.
    self.assertEqual(inspect.getsource(adapter.MaxTextForCausalLM.load_weights).count("self._maybe_fuse_mlp_wi("), 2)

  def test_standalone_mtp_fuses_its_mlp_blocks(self):
    # pylint: disable=protected-access
    from maxtext.layers import linears  # pylint: disable=import-outside-toplevel

    for enabled in (True, False):
      with self.subTest(rollout_fused_mlp=enabled):
        fake = types.SimpleNamespace(
            maxtext_config=types.SimpleNamespace(rollout_fused_mlp=enabled, logical_axis_rules=()),
            mtp_block="mtp",
            mesh=Mesh(np.array(jax.devices()[:1]), ("data",)),
        )
        with mock.patch.object(linears, "fuse_model_mlp_wi", return_value=1) as fuse:
          mtp.MaxTextMTPForCausalLM._maybe_fuse_mlp_wi(fake)
        if enabled:
          fuse.assert_called_once_with("mtp")
        else:
          fuse.assert_not_called()


if __name__ == "__main__":
  unittest.main()
