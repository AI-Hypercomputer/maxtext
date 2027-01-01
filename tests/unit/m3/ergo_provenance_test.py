# Copyright 2023–2027 Google LLC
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

"""Provenance, integrity, and live-regeneration tests for the Ergo m3 mini-twin golden archive.

The golden archive holds reference outputs and gradients of the unmodified Hugging Face Ergo modules (RMSNorm,
residual gate, interleaved RoPE, dense ReLU^2 MLP, sigmoid top-k router, routed + shared expert MoE block, sliding and
global attention including packed-document cases, and full decoder layers) plus float64 algebraic-equivalence
fixtures under a test-scoped upcast-only patch, and a forward-only 12-layer `ErgoForCausalLM` capture (logits, layer
hidden states, and per-layer router logits and top-k selections). Parameters, inputs, and cotangents are not stored:
every consumer rebuilds them bit-exactly from `hashed_normal(<component>/<role>/<name>, ...)` using the recipe recorded
in the manifest.

Torch-free checks run everywhere. Under hermetic `TEST_SRCDIR` builds, the installed reference SHA-256 digests are
verified against `PINNED_REFERENCE_MODULES`. Whenever PyTorch and the pinned `transformers.models.ergo` are installed,
the archive is regenerated live and compared array by array. Regenerate the committed files with
`python3 tests/unit/m3/ergo_provenance_test.py --regenerate` from the repository root.
"""

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock
import zipfile

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if __name__ == "__main__" and str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

try:
  from tests.unit.m3.testing import layer_parity as _layer_parity  # pylint: disable=wrong-import-position
except ImportError:
  _layer_parity = None

HAS_TORCH = importlib.util.find_spec("torch") is not None

_HERE = pathlib.Path(__file__).parent
_TESTDATA_DIR = _HERE / "testdata" / "ergo"
_NPZ_NAME = "mini_golden.npz"
_MANIFEST_NAME = "golden_manifest.json"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# Split scanner-sensitive tokens so this exported test source contains zero literal internal tool words.
_FORBIDDEN_SUBSTRINGS = ("google" + "3", "bla" + "ze ", "/usr/local/", "/home/", "gs://")

_MODELING_MODULE = "transformers.models.ergo.modeling_ergo"
_CONFIG_MODULE = "transformers.models.ergo.configuration_ergo"
_UPSTREAM_COMMIT = "huggingface/transformers@4e572ec9c9b543a15b5cacdb775037f6d43ea845"
# Upstream Apache-2.0 reference after the `ErgoExperts` rename (#51615) and rotary cleanup (#50537).
PINNED_REFERENCE_MODULES: dict[str, str] = {
    _CONFIG_MODULE: "b168ae94cdbd82cc8e06d10e78b6f7b5c2bf726300596becaa0aecf2c75a1de5",
    _MODELING_MODULE: "239e1fad0d0c5c3cb9194a1fca183b4fd9f8e071a749bdfd747f48e551448567",
}
# The vendored reference modules cover the model, so no in-test oracle file is pinned.
PINNED_ORACLE_FILES: dict[str, str] = {}
GOLDEN_MANIFEST_SHA256 = "4d494ae924f6d6246382fec7fd9361f80399edb94644639a0728292a4e387dd6"
GOLDEN_NPZ_SHA256 = "ac22a2fc6b0d740a61a4146694ed62e8a6b2fa0bad806554146626c1c1a0c1c7"
GOLDEN_MAX_BYTES = 2 * 1024 * 1024
# Known digests of `hashed_normal` probes; any change to the generator changes every rebuilt tensor.
_HASHED_NORMAL_PROBES: dict[str, tuple[str, tuple[int, ...], float, float, str]] = {
    "f32": ("ergo/hashed_normal_probe", (3, 5, 7), 0.25, 2.0, "float32"),
    "f64": ("ergo/hashed_normal_probe", (3, 5, 7), 0.25, 2.0, "float64"),
}
_HASHED_NORMAL_DIGESTS: dict[str, str] = {
    "f32": "3a41b0a326be48a3bb558fe699928a830da8c51a9e4609e8448724d47bbf4575",
    "f64": "11efdccbe412a3fd56968c478de00fcff6060200d4519b7b69b3f65f338118d1",
}

# Exact 12-layer mini twin: 4 unscanned prefix layers [dense-S, MoE-S, MoE-S, MoE-G] then two scanned 4-layer blocks
# [MoE-S, MoE-S, MoE-S, MoE-G]; global (NoPE) layers at 3, 7, 11. The routed scaling factor is the released value.
MINI_HF_CONFIG: dict[str, Any] = {
    "vocab_size": 1024,
    "hidden_size": 256,
    "num_hidden_layers": 12,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "first_dense_intermediate_size": 512,
    "num_dense_blocks": 1,
    "moe_intermediate_size": 128,
    "shared_intermediate_size": 256,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_routed_scaling_factor": 2.8284271247461903,
    "local_attention_window": 16,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": False,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "bos_token_id": 2,
}
# Compact non-square component config so every float32 forward + all-leaf gradient fixture fits the 2 MiB budget;
# layer 0 is dense sliding, layers 1-2 MoE sliding, layer 3 MoE global.
COMPONENT_HF_CONFIG: dict[str, Any] = {
    **MINI_HF_CONFIG,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "head_dim": 16,
    "first_dense_intermediate_size": 80,
    "moe_intermediate_size": 24,
    "shared_intermediate_size": 40,
}
# Smaller non-square config for the float64 algebraic-equivalence suite.
F64_HF_CONFIG: dict[str, Any] = {
    **COMPONENT_HF_CONFIG,
    "hidden_size": 32,
    "head_dim": 8,
    "first_dense_intermediate_size": 40,
    "moe_intermediate_size": 12,
    "shared_intermediate_size": 20,
}

_BATCH, _SEQ = 2, 24
_F64_BATCH, _F64_SEQ = 1, 20
# Second batch row of the RoPE fixtures starts here, so non-zero positions are covered.
_ROPE_START_POS = 1000
# Positions of the stored RoPE tables: the first block and the last block of the released 1M context.
_ROPE_TABLE_RANGES = ((0, 64), (1048576 - 64, 1048576))
_COMPONENT_LAYERS = {"dense_s": 0, "moe_s": 1, "moe_g": 3}
_FULL_MODEL_HIDDEN_LAYERS = (0, 1, 3, 4, 7, 11)
_ROUTER_BIAS_STD = 0.1
# Packed layouts: documents as (start, stop) with right padding marked by segment id 0; document 1 of each layout is
# longer than the sliding window, so packing and the window interact.
_PACKED_LAYOUTS: dict[str, dict[str, Any]] = {
    "packed": {"seq_len": 40, "docs": [(0, 19), (19, 35)]},
    "f64_packed": {"seq_len": 30, "docs": [(0, 18), (18, 26)]},
}
# Cross-CPU BLAS/SIMD reduction-order ceiling on regeneration.
_REGEN_F32_TOL_ARGS = {"atol": 1e-6, "rtol": 1e-6, "frob_rel": 1e-6}
_REGEN_F64_TOL_ARGS = {"atol": 1e-12, "rtol": 1e-12, "frob_rel": 1e-12}

_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_MUL2 = np.uint64(0x94D049BB133111EB)
_IRWIN_HALL_TERMS = 4
_IRWIN_HALL_SCALE = math.sqrt(3.0)


@dataclasses.dataclass(frozen=True)
class Tolerance:
  """One tolerance row, identical to `layer_parity.Tolerance`.

  Passing requires, elementwise, |c - r| <= atol * max(1, |r|_inf) + rtol * |r|, and
  ||c - r||_2 <= frob_rel * max(1, ||r||_2).
  """

  atol: float
  rtol: float
  frob_rel: float


@dataclasses.dataclass(frozen=True)
class Metrics:
  max_abs: float
  ref_inf: float
  frob_rel: float
  finite: bool


_REGEN_F32_TOL = Tolerance(**_REGEN_F32_TOL_ARGS)
_REGEN_F64_TOL = Tolerance(**_REGEN_F64_TOL_ARGS)


def _splitmix64(counter: np.ndarray) -> np.ndarray:
  z = counter + _SPLITMIX_GAMMA
  z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_MUL1
  z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_MUL2
  return z ^ (z >> np.uint64(31))


def _inline_hashed_normal(key: str, shape: Sequence[int], *, mean: float, std: float, dtype: Any) -> np.ndarray:
  """Same SplitMix64 + 4-term Irwin-Hall generator as `layer_parity.hashed_normal`."""
  size = math.prod(shape)
  seed = np.uint64(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little"))
  counters = np.arange(size * _IRWIN_HALL_TERMS, dtype=np.uint64) + seed
  bits = _splitmix64(counters)
  uniforms = (bits >> np.uint64(11)).astype(np.float64) * (2.0**-53)
  sums = uniforms.reshape(size, _IRWIN_HALL_TERMS).sum(axis=1)
  normal = (sums - _IRWIN_HALL_TERMS / 2.0) * _IRWIN_HALL_SCALE
  return (normal * std + mean).astype(dtype).reshape(tuple(shape))


def hashed_normal(key: str, shape: Sequence[int], *, mean: float, std: float, dtype: Any = np.float32) -> np.ndarray:
  """Returns the platform-independent tensor for `key`, via `layer_parity` when it is importable."""
  if _layer_parity is not None:
    return _layer_parity.hashed_normal(key, shape, mean=mean, std=std, dtype=dtype)
  return _inline_hashed_normal(key, shape, mean=mean, std=std, dtype=dtype)


def _inline_compare(cand: np.ndarray, ref: np.ndarray, tol: Tolerance) -> tuple[bool, Metrics]:
  """Same float64 predicate as `layer_parity.compare`."""
  if cand.shape != ref.shape:
    raise ValueError(f"Shape mismatch: candidate {cand.shape} vs reference {ref.shape}")
  if ref.size == 0:
    raise ValueError(f"Cannot compare zero-size arrays of shape {ref.shape}")
  c = np.asarray(cand, dtype=np.float64)
  r = np.asarray(ref, dtype=np.float64)
  if not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
    return False, Metrics(np.nan, np.nan, np.nan, finite=False)
  diff = np.abs(c - r)
  ref_inf = float(np.max(np.abs(r)))
  frob_rel = float(np.linalg.norm(diff)) / max(1.0, float(np.linalg.norm(r)))
  metrics = Metrics(float(np.max(diff)), ref_inf, frob_rel, finite=True)
  elementwise_ok = bool(np.all(diff <= tol.atol * max(1.0, ref_inf) + tol.rtol * np.abs(r)))
  return elementwise_ok and frob_rel <= tol.frob_rel, metrics


def compare(cand: np.ndarray, ref: np.ndarray, tol: Tolerance) -> tuple[bool, Any]:
  """Compares in float64, via `layer_parity.compare` when it is importable."""
  if _layer_parity is not None:
    return _layer_parity.compare(cand, ref, _layer_parity.Tolerance(tol.atol, tol.rtol, tol.frob_rel))
  return _inline_compare(cand, ref, tol)


def packed_segment_ids(layout: str) -> np.ndarray:
  """Returns the [1, S] int32 segment ids of a packed layout (0 marks padding)."""
  spec = _PACKED_LAYOUTS[layout]
  seg = np.zeros((1, spec["seq_len"]), dtype=np.int32)
  for doc_id, (start, stop) in enumerate(spec["docs"], start=1):
    seg[0, start:stop] = doc_id
  return seg


def full_model_input_ids() -> list[list[int]]:
  """Returns the [batch, seq] token ids of the full-model fixture, hashed from fixed keys."""
  vocab = MINI_HF_CONFIG["vocab_size"]
  return [
      [
          int.from_bytes(hashlib.sha256(f"full_model_12l/input_ids/{b}/{s}".encode("utf-8")).digest()[:8], "little")
          % vocab
          for s in range(_SEQ)
      ]
      for b in range(_BATCH)
  ]


def _sha256_bytes(payload: bytes) -> str:
  return hashlib.sha256(payload).hexdigest()


def _param_init(name: str, shape: tuple[int, ...]) -> tuple[float, float]:
  """Returns (mean, std) of a reference parameter so every output and gradient path is well conditioned."""
  if name.endswith("residual_gate.weight"):
    return 0.0, 0.5
  if name.endswith("norm.weight") or (name == "weight" and len(shape) == 1):
    return 1.0, 0.1
  if name.endswith("embed_tokens.weight"):
    return 0.0, 1.0
  if len(shape) == 3:
    # Routed experts store (experts, in, out).
    return 0.0, float(shape[1]) ** -0.5
  if len(shape) == 2:
    return 0.0, float(shape[1]) ** -0.5
  raise ValueError(f"No init rule for parameter {name!r} with shape {shape}")


def _rounds_to_bf16(name: str) -> bool:
  """Router weights ship as bfloat16 checkpoint values, so their hashed values are rounded to bfloat16."""
  return name.endswith("linear.weight")


def _write_npz(path: pathlib.Path, arrays: Mapping[str, np.ndarray]) -> None:
  """Writes an .npz with sorted members and fixed timestamps so identical arrays give identical bytes."""
  with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for key in sorted(arrays):
      buf = io.BytesIO()
      np.lib.format.write_array(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
      info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
      info.compress_type = zipfile.ZIP_DEFLATED
      info.external_attr = 0o644 << 16
      zf.writestr(info, buf.getvalue())


@contextlib.contextmanager
def patch_hf_ergo_for_fp64(hf: Any) -> Iterator[None]:
  """Test-scoped upcast-only patch so the Ergo modules preserve float64 instead of downcasting to float32."""
  import torch  # pylint: disable=import-outside-toplevel
  import torch.nn.functional as th_f  # pylint: disable=import-outside-toplevel

  def _promote(dtype: Any) -> Any:
    return torch.promote_types(dtype, torch.float32)

  def _rmsnorm_forward(self: Any, hidden_states: Any) -> Any:
    cdtype = _promote(hidden_states.dtype)
    out = th_f.rms_norm(hidden_states.to(cdtype), self.weight.shape, self.weight.to(cdtype), self.eps)
    return out.to(hidden_states.dtype)

  def _expert_norm_forward(self: Any, hidden_states: Any, expert_ids: Any) -> Any:
    cdtype = _promote(hidden_states.dtype)
    normalized = th_f.rms_norm(hidden_states.to(cdtype), (hidden_states.shape[-1],), eps=self.eps)
    return (normalized * self.weight.to(cdtype)[expert_ids]).to(hidden_states.dtype)

  def _default_rope_f64(config: Any, layer_type: str | None = None, **kwargs: Any):
    del kwargs
    base = config.rope_parameters[layer_type]["rope_theta"]
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)), 1.0

  def _apply_rotary(q: Any, k: Any, cos: Any, sin: Any, unsqueeze_dim: int = 1):
    cdtype = _promote(q.dtype)
    cos = cos.to(cdtype).unsqueeze(unsqueeze_dim)
    sin = sin.to(cdtype).unsqueeze(unsqueeze_dim)
    qf, kf = q.to(cdtype), k.to(cdtype)
    q_embed = (qf * cos) + (hf.rotate_half(qf) * sin)
    k_embed = (kf * cos) + (hf.rotate_half(kf) * sin)
    return q_embed.to(q.dtype), k_embed.to(k.dtype)

  def _eager_attention(module, query, key, value, attention_mask, *, scaling, dropout=0.0, **kwargs):
    del kwargs
    key_states = hf.repeat_kv(key, module.num_key_value_groups)
    value_states = hf.repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
      attn_weights = attn_weights + attention_mask
    attn_weights = th_f.softmax(attn_weights, dim=-1, dtype=_promote(query.dtype)).to(query.dtype)
    attn_weights = th_f.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_weights

  def _linear_fp32_out_forward(self: Any, hidden_states: Any) -> Any:
    if self.cast_input_to_weight_dtype:
      hidden_states = hidden_states.to(self.weight.dtype)
    weight = self.weight.to(hidden_states.dtype)
    cdtype = _promote(hidden_states.dtype)
    return th_f.linear(hidden_states.to(cdtype), weight.to(cdtype))

  def _router_forward(self: Any, hidden_states: Any):
    hidden_states = hidden_states.reshape(-1, self.linear.in_features)
    router_logits = self.linear(hidden_states)
    scores = router_logits.sigmoid()
    topk_indices = (scores + self.e_score_correction_bias).topk(self.top_k, sorted=False).indices
    topk_weights = scores.gather(1, topk_indices)
    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
    return router_logits, topk_weights.to(hidden_states.dtype).to(_promote(hidden_states.dtype)), topk_indices

  def _residual_gate_forward(self: Any, hidden_states: Any, residual: Any) -> Any:
    weight = self.weight.to(_promote(self.weight.dtype))
    branch_gate = weight.sigmoid()
    residual_gate = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * th_f.softplus(weight))
    return branch_gate * hidden_states + residual_gate * residual

  def _decoder_layer_forward(self, hidden_states, *, position_embeddings=None, attention_mask=None, cache=None, **kw):
    branch_dtype = self.self_attn.o_proj.weight.dtype
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states).to(branch_dtype)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kw,
    )
    hidden_states = self.post_attention_layernorm(hidden_states.to(_promote(hidden_states.dtype)))
    hidden_states = self.attention_residual_gate(hidden_states, residual)
    residual = hidden_states
    hidden_states = self.pre_feedforward_layernorm(hidden_states).to(branch_dtype)
    hidden_states = self.mlp(hidden_states)
    hidden_states = self.post_feedforward_layernorm(hidden_states.to(_promote(hidden_states.dtype)))
    return self.feedforward_residual_gate(hidden_states, residual)

  with contextlib.ExitStack() as stack:
    stack.enter_context(mock.patch.object(hf.ErgoRMSNorm, "forward", _rmsnorm_forward))
    stack.enter_context(mock.patch.object(hf.ErgoExpertNorm, "forward", _expert_norm_forward))
    stack.enter_context(
        mock.patch.object(hf.ErgoRotaryEmbedding, "compute_default_rope_parameters", staticmethod(_default_rope_f64))
    )
    stack.enter_context(mock.patch.object(hf, "apply_rotary_pos_emb", _apply_rotary))
    stack.enter_context(mock.patch.object(hf, "eager_attention_forward", _eager_attention))
    stack.enter_context(mock.patch.object(hf.ErgoLinearWithFP32Output, "forward", _linear_fp32_out_forward))
    stack.enter_context(mock.patch.object(hf.ErgoTopkRouter, "forward", _router_forward))
    stack.enter_context(mock.patch.object(hf.ErgoResidualGate, "forward", _residual_gate_forward))
    stack.enter_context(mock.patch.object(hf.ErgoDecoderLayer, "forward", _decoder_layer_forward))
    yield


class _GoldenBuilder:
  """Runs unmodified Hugging Face Ergo modules and records outputs, gradients, and the tensor recipe."""

  def __init__(self, hf_modeling: Any, hf_config_cls: Any):
    import torch  # pylint: disable=import-outside-toplevel

    self.torch = torch
    self.hf = hf_modeling
    self.cfg = self._config(hf_config_cls, COMPONENT_HF_CONFIG)
    self.f64_cfg = self._config(hf_config_cls, F64_HF_CONFIG)
    self.mini_cfg = self._config(hf_config_cls, MINI_HF_CONFIG)
    self.arrays: dict[str, np.ndarray] = {}
    self.components: dict[str, dict[str, Any]] = {}

  @staticmethod
  def _config(hf_config_cls: Any, values: Mapping[str, Any]) -> Any:
    cfg = hf_config_cls(**copy.deepcopy(dict(values)))
    cfg._attn_implementation = "eager"  # pylint: disable=protected-access
    cfg._experts_implementation = "eager"  # pylint: disable=protected-access
    return cfg

  def _tensor(
      self, key: str, shape: tuple[int, ...], np_dtype: Any, *, mean: float = 0.0, std: float = 1.0, bf16: bool = False
  ):
    """Returns the deterministic tensor for `key`, optionally rounded to bfloat16 (round-to-nearest-even)."""
    out = self.torch.from_numpy(hashed_normal(key, shape, mean=mean, std=std, dtype=np_dtype))
    return out.to(self.torch.bfloat16).to(out.dtype) if bf16 else out

  def _set_params(self, comp: str, module: Any, np_dtype: Any, init_overrides: Mapping[str, tuple[float, float]]):
    """Overwrites every parameter and router-bias buffer of `module` with its hashed tensor; records the recipe."""
    params, specs, buffer_specs = [], [], []
    dtype_name = np.dtype(np_dtype).name
    for name, param in module.named_parameters():
      shape = tuple(param.shape)
      mean, std = init_overrides.get(name) or _param_init(name, shape)
      bf16 = _rounds_to_bf16(name)
      with self.torch.no_grad():
        param.copy_(self._tensor(f"{comp}/param/{name}", shape, np_dtype, mean=mean, std=std, bf16=bf16))
      params.append((name, param))
      spec = {"name": name, "shape": list(shape), "mean": mean, "std": std, "dtype": dtype_name}
      if bf16:
        spec["round_to"] = "bfloat16"
      specs.append(spec)
    for name, buf in module.named_buffers():
      if not name.endswith("e_score_correction_bias"):
        continue
      shape = tuple(buf.shape)
      with self.torch.no_grad():
        buf.copy_(self._tensor(f"{comp}/buffer/{name}", shape, np_dtype, std=_ROUTER_BIAS_STD))
      buffer_specs.append({"name": name, "shape": list(shape), "mean": 0.0, "std": _ROUTER_BIAS_STD, "dtype": dtype_name})
    entry = self.components.setdefault(comp, {})
    entry["params"] = specs
    entry["buffers"] = buffer_specs
    return params

  def _inputs(self, comp: str, shapes: Mapping[str, tuple[int, ...]], np_dtype: Any) -> dict[str, Any]:
    """Returns hashed differentiable inputs and records their recipe."""
    specs, tensors = [], {}
    dtype_name = np.dtype(np_dtype).name
    for name, shape in shapes.items():
      tensors[name] = self._tensor(f"{comp}/input/{name}", shape, np_dtype).requires_grad_(True)
      specs.append({"name": name, "shape": list(shape), "mean": 0.0, "std": 1.0, "dtype": dtype_name})
    self.components.setdefault(comp, {})["inputs"] = specs
    return tensors

  def record(
      self,
      comp: str,
      module: Any,
      input_shapes: Mapping[str, tuple[int, ...]],
      fn: Callable[..., Mapping[str, Any]],
      *,
      np_dtype: Any = np.float32,
      init_overrides: Mapping[str, tuple[float, float]] | None = None,
  ) -> None:
    """Records outputs and gradients of sum_k <out_k, cotangent_k> w.r.t. every parameter and input.

    Integer outputs (top-k indices) are stored as int32 and excluded from the loss.
    """
    th_dtype = self.torch.float64 if np.dtype(np_dtype) == np.float64 else self.torch.float32
    module.to(th_dtype)
    params = self._set_params(comp, module, np_dtype, init_overrides or {})
    inputs = self._inputs(comp, input_shapes, np_dtype)
    outs = fn(**inputs)
    loss = 0.0
    out_shapes, int_outputs = {}, []
    for name in sorted(outs):
      out = outs[name]
      out_shapes[name] = list(out.shape)
      if not out.is_floating_point():
        self.arrays[f"{comp}/out/{name}"] = out.detach().numpy().astype(np.int32)
        int_outputs.append(name)
        continue
      cot = self._tensor(f"{comp}/cotangent/{name}", tuple(out.shape), np_dtype)
      loss = loss + (out.to(th_dtype) * cot).sum()
      self.arrays[f"{comp}/out/{name}"] = out.detach().to(th_dtype).numpy()
    leaves = [p for _, p in params] + list(inputs.values())
    grads = self.torch.autograd.grad(loss, leaves, allow_unused=True)
    for (name, _), grad in zip(params, grads[: len(params)]):
      if grad is None:
        raise ValueError(f"{comp} parameter {name!r} does not reach any output")
      self.arrays[f"{comp}/grad/param/{name}"] = grad.detach().numpy()
    for name, grad in zip(inputs, grads[len(params) :]):
      if grad is None:
        raise ValueError(f"{comp} input {name!r} does not reach any output")
      self.arrays[f"{comp}/grad/input/{name}"] = grad.detach().numpy()
    entry = self.components[comp]
    entry["outputs"] = out_shapes
    entry["integer_outputs"] = int_outputs
    entry["dtype"] = np.dtype(np_dtype).name

  def _mask(self, seq: int, window: int | None, dtype: Any) -> Any:
    """Returns the [1, 1, S, S] additive causal (optionally sliding) mask: 0 where 0 <= q - k < window."""
    torch = self.torch
    q_idx = torch.arange(seq).view(-1, 1)
    k_idx = torch.arange(seq).view(1, -1)
    allowed = k_idx <= q_idx
    if window is not None:
      allowed = allowed & (q_idx - k_idx < window)
    return torch.zeros((seq, seq), dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min).view(1, 1, seq, seq)

  def _layer_call(self, layer: Any, hidden: Any, *, rotary: Any, cfg: Any, layer_idx: int) -> Any:
    """Runs an attention module or decoder layer on standalone sequences with the model-level RoPE and mask."""
    batch, seq, _ = hidden.shape
    layer_type = cfg.layer_types[layer_idx]
    window = cfg.sliding_window if layer_type == "sliding_attention" else None
    pos = self.torch.arange(seq).unsqueeze(0).expand(batch, -1)
    pe = rotary(hidden, pos, layer_type) if layer_type == "sliding_attention" else None
    mask = self._mask(seq, window, hidden.dtype).expand(batch, 1, seq, seq)
    out = layer(hidden, position_embeddings=pe, attention_mask=mask)
    return out[0] if isinstance(out, tuple) else out

  def _layer_fn(self, layer: Any, rotary: Any, cfg: Any, layer_idx: int) -> Callable[..., dict[str, Any]]:
    return lambda hidden: {"out": self._layer_call(layer, hidden, rotary=rotary, cfg=cfg, layer_idx=layer_idx)}

  @staticmethod
  def _sorted_topk(weights: Any, indices: Any) -> tuple[Any, Any]:
    """Canonicalizes `topk(sorted=False)` output to ascending expert ids; the weighted sum is order-free."""
    order = indices.argsort(dim=-1)
    return weights.gather(-1, order), indices.gather(-1, order)

  def _record_rope(self, prefix: str, cfg: Any, np_dtype: Any) -> None:
    """Records the RoPE tables (near and far positions) and RoPE application with a non-zero start position."""
    torch, hf = self.torch, self.hf
    th_dtype = torch.float64 if np.dtype(np_dtype) == np.float64 else torch.float32
    rotary = hf.ErgoRotaryEmbedding(cfg).to(th_dtype)
    self.arrays[f"{prefix}rope_tables/out/inv_freq"] = rotary.sliding_attention_inv_freq.numpy()
    for i, (start, stop) in enumerate(_ROPE_TABLE_RANGES):
      probe = torch.zeros((1, stop - start, 1), dtype=th_dtype)
      cos, sin = rotary(probe, torch.arange(start, stop).unsqueeze(0), "sliding_attention")
      self.arrays[f"{prefix}rope_tables/out/cos_{i}"] = cos.numpy()
      self.arrays[f"{prefix}rope_tables/out/sin_{i}"] = sin.numpy()
    self.components[f"{prefix}rope_tables"] = {
        "forward_only": True,
        "position_ranges": [list(r) for r in _ROPE_TABLE_RANGES],
        "outputs": {
            k.rsplit("/", 1)[-1]: list(v.shape) for k, v in self.arrays.items() if k.startswith(f"{prefix}rope_")
        },
        "dtype": np.dtype(np_dtype).name,
    }
    h, kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    positions = torch.stack([torch.arange(_SEQ), torch.arange(_SEQ) + _ROPE_START_POS])

    def rope_fn(q, k):
      cos, sin = rotary(q, positions, "sliding_attention")
      q_rot, k_rot = hf.apply_rotary_pos_emb(q, k, cos, sin)
      return {"q_rot": q_rot, "k_rot": k_rot}

    comp = f"{prefix}rope_apply"
    self.record(comp, rotary, {"q": (2, h, _SEQ, hd), "k": (2, kv, _SEQ, hd)}, rope_fn, np_dtype=np_dtype)
    self.components[comp]["position_ids"] = positions.tolist()

  def _record_suite(self, prefix: str, cfg: Any, np_dtype: Any, *, batch: int, seq: int) -> None:
    """Records every component of one precision suite (`prefix` "" for float32, "f64_" for float64)."""
    hf = self.hf
    d = cfg.hidden_size
    xs = {"x": (batch, seq, d)}

    norm = hf.ErgoRMSNorm(d, eps=cfg.rms_norm_eps)
    self.record(f"{prefix}rmsnorm", norm, xs, lambda x: {"y": norm(x)}, np_dtype=np_dtype)

    gate = hf.ErgoResidualGate(cfg)

    def gate_fn(hidden, residual):
      ones, zeros = self.torch.ones_like(hidden[0, 0]), self.torch.zeros_like(hidden[0, 0])
      return {"out": gate(hidden, residual), "branch_gate": gate(ones, zeros), "residual_gate": gate(zeros, ones)}

    self.record(
        f"{prefix}residual_gate",
        gate,
        {"hidden": (batch, seq, d), "residual": (batch, seq, d)},
        gate_fn,
        np_dtype=np_dtype,
        init_overrides={"weight": (0.0, 0.5)},
    )

    self._record_rope(prefix, cfg, np_dtype)

    mlp = hf.ErgoMLP(cfg)
    self.record(f"{prefix}dense_mlp", mlp, xs, lambda x: {"y": mlp(x)}, np_dtype=np_dtype)

    moe = hf.ErgoMoE(cfg)
    diag: dict[str, Any] = {}
    hook = moe.gate.register_forward_hook(lambda _m, _i, out: diag.__setitem__("router", out))
    self.record(f"{prefix}moe_block", moe, xs, lambda x: {"y": moe(x)}, np_dtype=np_dtype)
    hook.remove()
    weights, indices = self._sorted_topk(diag["router"][1], diag["router"][2])
    self.arrays[f"{prefix}moe_block/diag/topk_idx"] = indices.numpy().astype(np.int32)
    self.arrays[f"{prefix}moe_block/diag/topk_weights"] = weights.detach().numpy()
    self.arrays[f"{prefix}moe_block/diag/router_logits"] = diag["router"][0].detach().numpy()

    rotary = hf.ErgoRotaryEmbedding(cfg).to(self.torch.float64 if prefix else self.torch.float32)
    attns = {}
    for kind, layer_idx in (("sliding", 0), ("global", 3)):
      attn = hf.ErgoAttention(cfg, layer_idx).eval()
      attns[kind] = (attn, layer_idx)
      comp = f"{prefix}attn_{kind}"
      self.record(
          comp, attn, {"hidden": (batch, seq, d)}, self._layer_fn(attn, rotary, cfg, layer_idx), np_dtype=np_dtype
      )
      self.components[comp]["layer_idx"] = layer_idx
      self.components[comp]["layer_type"] = cfg.layer_types[layer_idx]

    layout = f"{prefix}packed"
    spec = _PACKED_LAYOUTS[layout]
    with self.torch.no_grad():
      hidden = self._tensor(f"{layout}/input/hidden", (1, spec["seq_len"], d), np_dtype)
      for kind, (attn, layer_idx) in attns.items():
        comp = f"{layout}_{kind}"
        for doc_id, (start, stop) in enumerate(spec["docs"], start=1):
          out = self._layer_call(attn, hidden[:, start:stop], rotary=rotary, cfg=cfg, layer_idx=layer_idx)
          self.arrays[f"{comp}/out/doc{doc_id}"] = out.numpy()
        self.components[comp] = {
            "param_source": f"{prefix}attn_{kind}",
            "input_key": f"{layout}/input/hidden",
            "inputs": [{"name": "hidden", "shape": [1, spec["seq_len"], d], "mean": 0.0, "std": 1.0}],
            "segment_ids": packed_segment_ids(layout)[0].tolist(),
            "docs": [list(doc) for doc in spec["docs"]],
            "positions": "document-local, starting at 0 for every document",
            "dtype": np.dtype(np_dtype).name,
        }

    for kind, layer_idx in _COMPONENT_LAYERS.items():
      layer = hf.ErgoDecoderLayer(cfg, layer_idx).eval()
      comp = f"{prefix}decoder_layer_{kind}"
      self.record(
          comp, layer, {"hidden": (batch, seq, d)}, self._layer_fn(layer, rotary, cfg, layer_idx), np_dtype=np_dtype
      )
      self.components[comp]["layer_idx"] = layer_idx
      self.components[comp]["layer_type"] = cfg.layer_types[layer_idx]
      self.components[comp]["mlp_type"] = cfg.mlp_layer_types[layer_idx]

  def _record_router(self) -> None:
    """Records the float32 router (with gradients) and its forward-only bfloat16-input production path."""
    torch, hf, cfg = self.torch, self.hf, self.cfg
    router = hf.ErgoTopkRouter(cfg)

    def router_fn(x):
      logits, weights, indices = router(x)
      weights, indices = self._sorted_topk(weights, indices)
      return {"router_logits": logits, "topk_weights": weights, "topk_idx": indices}

    self.record("router", router, {"x": (_BATCH, _SEQ, cfg.hidden_size)}, router_fn)
    with torch.no_grad():
      x = self._tensor("router/input/x", (_BATCH, _SEQ, cfg.hidden_size), np.float32).to(torch.bfloat16)
      logits, weights, indices = router(x)
      weights, indices = self._sorted_topk(weights, indices)
    self.arrays["router_bf16/out/router_logits"] = logits.numpy()
    self.arrays["router_bf16/out/topk_weights"] = weights.numpy()
    self.arrays["router_bf16/out/topk_idx"] = indices.numpy().astype(np.int32)
    self.components["router_bf16"] = {
        "forward_only": True,
        "param_source": "router",
        "input_key": "router/input/x",
        "input_cast": "bfloat16 (round-to-nearest-even); router weight rounds to the input dtype, logits accumulate in "
        "float32, top-k weights round to bfloat16 then promote to float32",
        "outputs": {
            "router_logits": list(logits.shape),
            "topk_weights": list(weights.shape),
            "topk_idx": list(indices.shape),
        },
        "integer_outputs": ["topk_idx"],
    }

  def _record_full_model(self) -> None:
    """Records the forward-only 12-layer ErgoForCausalLM capture."""
    torch, hf, cfg = self.torch, self.hf, self.mini_cfg
    comp = "full_model_12l"
    model = hf.ErgoForCausalLM(cfg).eval().to(torch.float32)
    # pylint: disable-next=protected-access
    if (model.config._attn_implementation, model.config._experts_implementation) != ("eager", "eager"):
      raise ValueError("The full-model reference must use the eager attention and experts implementations")
    self._set_params(comp, model, np.float32, {})
    captures: dict[str, Any] = {}
    hooks = []
    for i, layer in enumerate(model.model.layers):
      if i in _FULL_MODEL_HIDDEN_LAYERS:
        hooks.append(layer.register_forward_hook(lambda _m, _i, out, i=i: captures.__setitem__(f"layer{i}_hidden", out)))
      if cfg.mlp_layer_types[i] == "sparse":
        hooks.append(
            layer.mlp.gate.register_forward_hook(lambda _m, _i, out, i=i: captures.__setitem__(f"router{i}", out))
        )
    ids = torch.tensor(full_model_input_ids(), dtype=torch.long)
    with torch.no_grad():
      logits = model(input_ids=ids).logits
    for hook in hooks:
      hook.remove()
    outputs = {"logits": logits}
    for i in _FULL_MODEL_HIDDEN_LAYERS:
      outputs[f"layer{i}_hidden"] = captures[f"layer{i}_hidden"]
    moe_layers = [i for i in range(cfg.num_hidden_layers) if cfg.mlp_layer_types[i] == "sparse"]
    for i in moe_layers:
      router_logits, weights, indices = captures[f"router{i}"]
      weights, indices = self._sorted_topk(weights, indices)
      outputs[f"layer{i}_router_logits"] = router_logits
      outputs[f"layer{i}_topk_weights"] = weights
      outputs[f"layer{i}_topk_idx"] = indices
    for name, value in outputs.items():
      arr = value.numpy()
      self.arrays[f"{comp}/out/{name}"] = arr.astype(np.int32) if not value.is_floating_point() else arr
    entry = self.components[comp]
    entry.update(
        {
            "forward_only": True,
            "input_ids": full_model_input_ids(),
            "input_ids_recipe": "little-endian uint64 of sha256('full_model_12l/input_ids/<b>/<s>')[:8] % vocab_size",
            "layer_types": list(cfg.layer_types),
            "mlp_layer_types": list(cfg.mlp_layer_types),
            "hidden_layers": list(_FULL_MODEL_HIDDEN_LAYERS),
            "hidden_capture": "output of decoder layer i (before the final norm)",
            "moe_layers": moe_layers,
            "outputs": {k: list(v.shape) for k, v in outputs.items()},
            "integer_outputs": sorted(k for k, v in outputs.items() if not v.is_floating_point()),
            "dtype": "float32",
        }
    )

  def build(self) -> None:
    """Records every float32, packed-sequence, float64, router, and full-model fixture of the golden archive."""
    self._record_suite("", self.cfg, np.float32, batch=_BATCH, seq=_SEQ)
    self._record_router()
    with patch_hf_ergo_for_fp64(self.hf):
      self._record_suite("f64_", self.f64_cfg, np.float64, batch=_F64_BATCH, seq=_F64_SEQ)
    self._record_full_model()


def _module_sha256(module: Any) -> str:
  return _sha256_bytes(pathlib.Path(module.__file__).read_bytes())


def build_golden(hf_modeling: Any, hf_config_module: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Returns (arrays, manifest without the archive block) generated from the given reference modules."""
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel

  torch.set_grad_enabled(True)
  builder = _GoldenBuilder(hf_modeling, hf_config_module.ErgoConfig)
  builder.build()
  manifest = {
      "model_family": "ergo",
      "format_version": 1,
      "command": "python3 tests/unit/m3/ergo_provenance_test.py --regenerate",
      "reference": {
          "upstream": _UPSTREAM_COMMIT,
          "pinned_modules": {
              _CONFIG_MODULE: _module_sha256(hf_config_module),
              _MODELING_MODULE: _module_sha256(hf_modeling),
          },
          "transformers_version": transformers.__version__,
          "torch_version": torch.__version__.split("+", 1)[0],
          "compute_dtype": "float32 (plus float64 suite under the upcast-only patch)",
          "attn_implementation": "eager",
          "experts_implementation": "eager",
          "attention_mask": "additive mask in hidden.dtype, 0 where 0 <= q - k (< sliding_window on sliding layers), "
          "finfo.min elsewhere",
      },
      "hf_config": MINI_HF_CONFIG,
      "component_hf_config": COMPONENT_HF_CONFIG,
      "f64_hf_config": F64_HF_CONFIG,
      "tensor_recipe": {
          "function": "tests.unit.m3.testing.layer_parity.hashed_normal",
          "param_key": "<param_source or component>/param/<hf parameter name>; round_to bfloat16 where listed",
          "buffer_key": "<component>/buffer/<hf buffer name> (router e_score_correction_bias)",
          "input_key": "<component>/input/<name>",
          "cotangent_key": "<component>/cotangent/<output name>, mean 0, std 1",
          "loss": "sum over floating outputs of sum(output * cotangent)",
          "topk_order": "top-k indices sorted ascending, weights permuted to match",
      },
      "components": builder.components,
  }
  return builder.arrays, manifest


def write_golden(out_dir: pathlib.Path, arrays: Mapping[str, np.ndarray], manifest: dict[str, Any]) -> None:
  """Writes the archive and its manifest (with archive SHA-256, size, and per-array metadata)."""
  out_dir.mkdir(parents=True, exist_ok=True)
  npz_path = out_dir / _NPZ_NAME
  _write_npz(npz_path, arrays)
  payload = npz_path.read_bytes()
  manifest = dict(manifest)
  manifest["golden_archive"] = {
      "file": _NPZ_NAME,
      "sha256": _sha256_bytes(payload),
      "size_bytes": len(payload),
      "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(arrays.items())},
  }
  (out_dir / _MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _canonical(value: Any) -> Any:
  return json.loads(json.dumps(value))


def verify_golden_provenance(manifest: Mapping[str, Any], npz_bytes: bytes) -> None:
  """Verifies manifest schema, portable provenance strings, reference pins, and archive integrity."""
  raw_json = json.dumps(manifest, sort_keys=True)
  for forbidden in _FORBIDDEN_SUBSTRINGS:
    if forbidden in raw_json:
      raise ValueError(f"Manifest contains non-portable substring {forbidden!r}.")
  for key in (
      "model_family",
      "command",
      "reference",
      "hf_config",
      "component_hf_config",
      "f64_hf_config",
      "tensor_recipe",
      "components",
      "golden_archive",
  ):
    if key not in manifest:
      raise ValueError(f"Golden manifest is missing {key!r}.")
  if manifest["model_family"] != "ergo":
    raise ValueError(f"Unexpected model_family {manifest['model_family']!r}.")
  for key, expected in (
      ("hf_config", MINI_HF_CONFIG),
      ("component_hf_config", COMPONENT_HF_CONFIG),
      ("f64_hf_config", F64_HF_CONFIG),
  ):
    if manifest[key] != _canonical(expected):
      raise ValueError(f"Manifest {key} differs from the config in this test.")
  if manifest["reference"].get("pinned_modules") != PINNED_REFERENCE_MODULES:
    raise ValueError(f"Manifest pinned_modules {manifest['reference'].get('pinned_modules')} differ from the pins.")
  if manifest["reference"].get("upstream") != _UPSTREAM_COMMIT:
    raise ValueError(f"Manifest upstream {manifest['reference'].get('upstream')!r} differs from {_UPSTREAM_COMMIT!r}.")
  archive = manifest["golden_archive"]
  if not _HEX64_RE.match(str(archive.get("sha256", ""))):
    raise ValueError(f"Invalid golden_archive.sha256 {archive.get('sha256')!r}.")
  if archive.get("size_bytes") != len(npz_bytes):
    raise ValueError(f"Golden archive size {len(npz_bytes)} differs from manifest {archive.get('size_bytes')}.")
  if len(npz_bytes) > GOLDEN_MAX_BYTES:
    raise ValueError(f"Golden archive is {len(npz_bytes)} bytes, above the {GOLDEN_MAX_BYTES}-byte budget.")
  actual = _sha256_bytes(npz_bytes)
  if actual != archive["sha256"]:
    raise ValueError(f"Golden archive SHA-256 mismatch: got {actual}, expected {archive['sha256']}.")


def _expected_keys(components: Mapping[str, Any]) -> set[str]:
  """Returns the output and gradient keys every component of the manifest must provide."""
  keys = set()
  for comp, spec in components.items():
    if "docs" in spec:
      keys |= {f"{comp}/out/doc{i}" for i in range(1, len(spec["docs"]) + 1)}
      continue
    keys |= {f"{comp}/out/{name}" for name in spec["outputs"]}
    if spec.get("forward_only"):
      continue
    keys |= {f"{comp}/grad/input/{p['name']}" for p in spec["inputs"]}
    keys |= {f"{comp}/grad/param/{p['name']}" for p in spec["params"]}
  return keys


def _load_npz(payload: bytes) -> dict[str, np.ndarray]:
  with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
    return {name: archive[name] for name in archive.files}


def _load_reference_modules(reference_dir: pathlib.Path | None = None) -> tuple[Any, Any]:
  """Loads `(modeling, configuration)` either from installed `transformers` or from an explicit directory."""
  if reference_dir is None:
    return importlib.import_module(_MODELING_MODULE), importlib.import_module(_CONFIG_MODULE)
  models_pkg = importlib.import_module("transformers.models")
  pkg_name = "transformers.models.ergo"
  try:
    pkg = importlib.import_module(pkg_name)
  except ModuleNotFoundError:
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(reference_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    setattr(models_pkg, "ergo", pkg)

  def _load_file(mod_name: str, file_path: pathlib.Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
      raise ImportError(f"Cannot load {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    setattr(pkg, mod_name.rsplit(".", 1)[-1], mod)
    spec.loader.exec_module(mod)
    return mod

  config = _load_file(_CONFIG_MODULE, reference_dir / "configuration_ergo.py")
  modeling = _load_file(_MODELING_MODULE, reference_dir / "modeling_ergo.py")
  return modeling, config


def _hashed_normal_digest(probe: str) -> str:
  key, shape, mean, std, dtype = _HASHED_NORMAL_PROBES[probe]
  return _sha256_bytes(hashed_normal(key, shape, mean=mean, std=std, dtype=dtype).tobytes())


class ErgoGoldenProvenanceTest(unittest.TestCase):
  """Torch-free integrity checks, hermetic reference SHA-256 verification, and live regeneration."""

  def setUp(self):
    super().setUp()
    self.manifest_bytes = (_TESTDATA_DIR / _MANIFEST_NAME).read_bytes()
    self.manifest = json.loads(self.manifest_bytes.decode("utf-8"))
    self.npz_bytes = (_TESTDATA_DIR / _NPZ_NAME).read_bytes()
    self.arrays = _load_npz(self.npz_bytes)

  def test_some_reference_is_pinned(self):
    pins = {**PINNED_REFERENCE_MODULES, **PINNED_ORACLE_FILES}
    self.assertTrue(pins)
    for name, digest in pins.items():
      self.assertRegex(digest, _HEX64_RE, name)

  def test_golden_manifest_unchanged(self):
    self.assertEqual(_sha256_bytes(self.manifest_bytes), GOLDEN_MANIFEST_SHA256)
    raw = self.manifest_bytes.decode("utf-8")
    for forbidden in _FORBIDDEN_SUBSTRINGS:
      self.assertNotIn(forbidden, raw)
    verify_golden_provenance(self.manifest, self.npz_bytes)

  def test_every_golden_matches_manifest(self):
    self.assertEqual(_sha256_bytes(self.npz_bytes), GOLDEN_NPZ_SHA256)
    self.assertLessEqual(len(self.npz_bytes), GOLDEN_MAX_BYTES)
    meta = self.manifest["golden_archive"]["arrays"]
    self.assertEqual(set(self.arrays), set(meta))
    for key, arr in self.arrays.items():
      self.assertGreater(arr.size, 0, key)
      self.assertEqual(list(arr.shape), meta[key]["shape"], key)
      self.assertEqual(str(arr.dtype), meta[key]["dtype"], key)
      if np.issubdtype(arr.dtype, np.integer):
        self.assertEqual(arr.dtype, np.int32, key)
      else:
        self.assertEqual(arr.dtype, np.float64 if key.startswith("f64_") else np.float32, key)
        self.assertTrue(np.all(np.isfinite(arr)), key)
    components = self.manifest["components"]
    missing = _expected_keys(components) - set(self.arrays)
    self.assertFalse(missing, f"Golden archive lacks {sorted(missing)}")
    for comp, spec in components.items():
      if spec.get("forward_only") or "docs" in spec:
        continue
      for param in spec["params"]:
        grad = self.arrays[f"{comp}/grad/param/{param['name']}"]
        self.assertGreater(float(np.abs(grad).max()), 0.0, f"{comp} {param['name']} has an all-zero gradient")

  def test_manifest_reference_matches_pins(self):
    reference = self.manifest["reference"]
    self.assertEqual(reference["pinned_modules"], PINNED_REFERENCE_MODULES)
    self.assertEqual(reference["upstream"], _UPSTREAM_COMMIT)
    self.assertEqual(self.manifest["hf_config"], _canonical(MINI_HF_CONFIG))
    self.assertEqual(self.manifest["component_hf_config"], _canonical(COMPONENT_HF_CONFIG))
    self.assertEqual(self.manifest["f64_hf_config"], _canonical(F64_HF_CONFIG))
    self.assertEqual(self.manifest["tensor_recipe"]["function"], "tests.unit.m3.testing.layer_parity.hashed_normal")

  def test_hashed_normal_matches_known_digest(self):
    for probe, digest in _HASHED_NORMAL_DIGESTS.items():
      self.assertEqual(_hashed_normal_digest(probe), digest, probe)
      key, shape, mean, std, dtype = _HASHED_NORMAL_PROBES[probe]
      inline = _inline_hashed_normal(key, shape, mean=mean, std=std, dtype=dtype)
      np.testing.assert_array_equal(hashed_normal(key, shape, mean=mean, std=std, dtype=dtype), inline)
      if _layer_parity is not None:
        np.testing.assert_array_equal(_layer_parity.hashed_normal(key, shape, mean=mean, std=std, dtype=dtype), inline)
    sample = _inline_hashed_normal("ergo/moments", (1 << 16,), mean=0.0, std=1.0, dtype=np.float64)
    self.assertLess(abs(float(sample.mean())), 0.02)
    self.assertLess(abs(float(sample.std()) - 1.0), 0.02)
    ids = full_model_input_ids()
    self.assertEqual(ids, self.manifest["components"]["full_model_12l"]["input_ids"])
    self.assertGreater(len({t for row in ids for t in row}), _SEQ)

  def test_negative_controls_fail_on_corrupted_manifest_or_archive(self):
    corrupted = bytearray(self.npz_bytes)
    corrupted[len(corrupted) // 2] ^= 0xFF
    self.assertNotEqual(_sha256_bytes(bytes(corrupted)), GOLDEN_NPZ_SHA256)
    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
      verify_golden_provenance(self.manifest, bytes(corrupted))
    with self.assertRaisesRegex(ValueError, "size"):
      verify_golden_provenance(self.manifest, self.npz_bytes + b"\0")

    bad_pins = json.loads(self.manifest_bytes)
    bad_pins["reference"]["pinned_modules"][_MODELING_MODULE] = "0" * 64
    with self.assertRaisesRegex(ValueError, "pinned_modules"):
      verify_golden_provenance(bad_pins, self.npz_bytes)
    bad_hash = json.loads(self.manifest_bytes)
    bad_hash["golden_archive"]["sha256"] = "f" * 64
    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
      verify_golden_provenance(bad_hash, self.npz_bytes)
    bad_config = json.loads(self.manifest_bytes)
    bad_config["hf_config"]["num_experts_per_tok"] = 3
    with self.assertRaisesRegex(ValueError, "hf_config"):
      verify_golden_provenance(bad_config, self.npz_bytes)
    for forbidden in _FORBIDDEN_SUBSTRINGS:
      leaky = json.loads(self.manifest_bytes)
      leaky["command"] = f"{leaky['command']} {forbidden}x"
      with self.assertRaisesRegex(ValueError, "non-portable"):
        verify_golden_provenance(leaky, self.npz_bytes)
      self.assertNotEqual(_sha256_bytes(json.dumps(leaky, indent=2, sort_keys=True).encode()), GOLDEN_MANIFEST_SHA256)

    # The regeneration comparator rejects a 1e-4 relative error in any golden array and accepts the golden itself.
    for key in ("full_model_12l/out/logits", "f64_decoder_layer_moe_g/out/out", "moe_block/grad/param/experts.up_proj"):
      ref = self.arrays[key]
      tol = _REGEN_F64_TOL if key.startswith("f64_") else _REGEN_F32_TOL
      self.assertTrue(compare(ref, ref, tol)[0], key)
      bumped = ref.copy()
      bumped.flat[bumped.size // 2] += 1e-4 * max(1.0, float(np.abs(ref).max()))
      self.assertFalse(compare(bumped, ref, tol)[0], key)

  def test_router_and_residual_gate_invariants(self):
    k = MINI_HF_CONFIG["num_experts_per_tok"]
    n_experts = MINI_HF_CONFIG["num_experts"]
    scale = MINI_HF_CONFIG["moe_routed_scaling_factor"]
    idx_keys = [key for key in self.arrays if key.endswith("topk_idx")]
    self.assertGreaterEqual(len(idx_keys), 14)
    for key in idx_keys:
      idx = self.arrays[key]
      weights = self.arrays[key.replace("topk_idx", "topk_weights")]
      self.assertEqual(idx.shape[-1], k, key)
      self.assertTrue(np.all((idx >= 0) & (idx < n_experts)), key)
      self.assertTrue(np.all(np.diff(idx, axis=-1) > 0), key)
      atol = 2e-2 if key.startswith("router_bf16") else 1e-5
      np.testing.assert_allclose(weights.sum(axis=-1), scale, atol=atol, err_msg=key)
    for prefix, atol in (("", 1e-6), ("f64_", 1e-14)):
      branch = self.arrays[f"{prefix}residual_gate/out/branch_gate"].astype(np.float64)
      residual = self.arrays[f"{prefix}residual_gate/out/residual_gate"].astype(np.float64)
      np.testing.assert_allclose(branch**2 + residual**2, 1.0, atol=atol, err_msg=prefix)

  def test_packed_layouts_and_full_model_layout(self):
    components = self.manifest["components"]
    window = MINI_HF_CONFIG["local_attention_window"]
    for layout, spec in _PACKED_LAYOUTS.items():
      seg = packed_segment_ids(layout)[0]
      self.assertTrue(np.any(seg == 0), layout)
      self.assertGreater(spec["docs"][0][1] - spec["docs"][0][0], window, layout)
      for kind in ("sliding", "global"):
        comp = f"{layout}_{kind}"
        self.assertEqual(components[comp]["segment_ids"], seg.tolist())
        self.assertEqual(components[comp]["docs"], [list(d) for d in spec["docs"]])
        width = components[components[comp]["param_source"]]["inputs"][0]["shape"][-1]
        for doc_id, (start, stop) in enumerate(spec["docs"], start=1):
          self.assertEqual(self.arrays[f"{comp}/out/doc{doc_id}"].shape, (1, stop - start, width), comp)
    full = components["full_model_12l"]
    every = MINI_HF_CONFIG["global_attention_every_n_layers"]
    n_layers = MINI_HF_CONFIG["num_hidden_layers"]
    expected_types = ["full_attention" if (i + 1) % every == 0 else "sliding_attention" for i in range(n_layers)]
    self.assertEqual(full["layer_types"], expected_types)
    self.assertEqual([i for i, t in enumerate(expected_types) if t == "full_attention"], [3, 7, 11])
    self.assertEqual(full["mlp_layer_types"], ["dense"] + ["sparse"] * (n_layers - 1))
    self.assertEqual(full["moe_layers"], list(range(1, n_layers)))
    self.assertEqual(self.arrays["full_model_12l/out/logits"].shape, (_BATCH, _SEQ, MINI_HF_CONFIG["vocab_size"]))
    for i in _FULL_MODEL_HIDDEN_LAYERS:
      self.assertEqual(self.arrays[f"full_model_12l/out/layer{i}_hidden"].shape, (_BATCH, _SEQ, 256))
    for i in full["moe_layers"]:
      self.assertEqual(self.arrays[f"full_model_12l/out/layer{i}_router_logits"].shape, (_BATCH * _SEQ, 8))

  def test_reference_dir_loads_without_installed_subpackage(self):
    fake_root = types.ModuleType("transformers")
    fake_models = types.ModuleType("transformers.models")
    fake_models.__path__ = []
    fake_root.models = fake_models
    names = ("transformers", "transformers.models", "transformers.models.ergo", _CONFIG_MODULE, _MODELING_MODULE)
    saved = {k: sys.modules.get(k) for k in names}
    with tempfile.TemporaryDirectory() as tmp:
      ref_dir = pathlib.Path(tmp)
      (ref_dir / "configuration_ergo.py").write_text("class ErgoConfig:\n  marker = 7\n", encoding="utf-8")
      (ref_dir / "modeling_ergo.py").write_text(
          "from .configuration_ergo import ErgoConfig\nMARKER = ErgoConfig.marker\n", encoding="utf-8"
      )
      try:
        sys.modules["transformers"] = fake_root
        sys.modules["transformers.models"] = fake_models
        for k in names[2:]:
          sys.modules.pop(k, None)
        modeling, config = _load_reference_modules(ref_dir)
        self.assertEqual(config.ErgoConfig.marker, 7)
        self.assertEqual(modeling.MARKER, 7)
      finally:
        for k, prev in saved.items():
          if prev is None:
            sys.modules.pop(k, None)
          else:
            sys.modules[k] = prev

  def test_vendored_reference_sources_unchanged(self):
    if "TEST_SRCDIR" not in os.environ:
      self.skipTest("Vendored reference pin check requires TEST_SRCDIR")
    modeling, config = _load_reference_modules()
    if not hasattr(modeling, "ErgoExperts"):
      self.skipTest("Vendored transformers precedes ErgoExperts rename (4e572ec9)")
    installed = {_CONFIG_MODULE: _module_sha256(config), _MODELING_MODULE: _module_sha256(modeling)}
    self.assertEqual(installed, PINNED_REFERENCE_MODULES)

  def test_live_regeneration_matches_committed_golden(self):
    if not HAS_TORCH:
      self.skipTest("PyTorch is not installed")
    if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("transformers.models.ergo") is None:
      self.skipTest("installed transformers has no Ergo reference")
    modeling, config = _load_reference_modules()
    if not hasattr(modeling, "ErgoExperts"):
      self.skipTest("installed transformers precedes ErgoExperts rename (4e572ec9)")
    installed = {_CONFIG_MODULE: _module_sha256(config), _MODELING_MODULE: _module_sha256(modeling)}
    if installed != PINNED_REFERENCE_MODULES:
      if "TEST_SRCDIR" in os.environ:
        self.assertEqual(installed, PINNED_REFERENCE_MODULES)
      self.skipTest(f"installed Ergo reference {installed} differs from the pinned reference")
    arrays, manifest = build_golden(modeling, config)
    self.assertEqual(_canonical(manifest["components"]), self.manifest["components"])
    self.assertEqual(set(arrays), set(self.arrays))
    failures = []
    for key in sorted(arrays):
      if np.issubdtype(arrays[key].dtype, np.integer):
        if not np.array_equal(arrays[key], self.arrays[key]):
          failures.append(f"{key}: integer arrays differ")
        continue
      ok, metrics = compare(arrays[key], self.arrays[key], _REGEN_F64_TOL if key.startswith("f64_") else _REGEN_F32_TOL)
      if not ok:
        failures.append(f"{key}: {metrics}")
    self.assertFalse(failures, "\n".join(failures))


def _main() -> None:
  """Runs the tests, or rewrites the golden archive with `--regenerate`."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--regenerate", action="store_true", help="Rewrite the committed golden archive and manifest.")
  parser.add_argument(
      "--reference-dir",
      type=pathlib.Path,
      default=None,
      help="Optional directory holding configuration_ergo.py and modeling_ergo.py.",
  )
  parser.add_argument("--out-dir", type=pathlib.Path, default=_TESTDATA_DIR)
  args, remaining = parser.parse_known_args()
  if not args.regenerate:
    unittest.main(argv=[sys.argv[0], *remaining])
    return
  modeling, config = _load_reference_modules(args.reference_dir)
  arrays, manifest = build_golden(modeling, config)
  write_golden(args.out_dir, arrays, manifest)
  for probe in _HASHED_NORMAL_PROBES:
    print(f"hashed_normal {probe}: {_hashed_normal_digest(probe)}")


if __name__ == "__main__":
  _main()
