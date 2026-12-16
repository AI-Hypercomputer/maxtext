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

"""Torch-free core numerical parity, negative-control, and config tests for Ergo m3."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
import dataclasses
import functools
import json
import math
import os
import pathlib
import sys
import tempfile
from typing import Any

_REPO_ROOT = pathlib.Path(os.path.abspath(__file__)).parents[3]
if __name__ == "__main__" and str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if not os.environ.get("TEST_SRCDIR") and str(_SRC_ROOT) not in sys.path:
  sys.path.insert(0, str(_SRC_ROOT))

from absl.testing import absltest  # pylint: disable=wrong-import-position
from absl.testing import parameterized  # pylint: disable=wrong-import-position
from flax import nnx  # pylint: disable=wrong-import-position
import jax  # pylint: disable=wrong-import-position
import jax.numpy as jnp  # pylint: disable=wrong-import-position
import ml_dtypes  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position

from maxtext.m3.infra import remat as m3_remat  # pylint: disable=wrong-import-position
from maxtext.m3.infra import scan as m3_scan  # pylint: disable=wrong-import-position
from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=wrong-import-position
from maxtext.m3.models import ergo as m3_ergo  # pylint: disable=wrong-import-position
from tests.unit.m3 import ergo_provenance_test as prov  # pylint: disable=wrong-import-position

_TESTDATA_DIR = pathlib.Path(__file__).parent / "testdata" / "ergo"
_F32_TOL = prov.Tolerance(atol=1e-5, rtol=1e-5, frob_rel=1e-5)
_F64_TOL = prov.Tolerance(atol=1e-10, rtol=1e-10, frob_rel=1e-10)


@functools.lru_cache(maxsize=1)
def _load_manifest() -> dict[str, Any]:
  with open(_TESTDATA_DIR / "golden_manifest.json", "r", encoding="utf-8") as f:
    return json.load(f)


@functools.lru_cache(maxsize=1)
def _load_npz() -> dict[str, np.ndarray]:
  with np.load(_TESTDATA_DIR / "mini_golden.npz", allow_pickle=False) as archive:
    return {k: archive[k] for k in archive.files}


@contextlib.contextmanager
def _x64_enabled(enabled: bool) -> Iterator[None]:
  prev = bool(jax.config.jax_enable_x64)
  jax.config.update("jax_enable_x64", enabled)
  try:
    yield
  finally:
    jax.config.update("jax_enable_x64", prev)


def _rebuild_tensor(comp_key: str, role: str, spec_entry: Mapping[str, Any]) -> np.ndarray:
  """Rebuilds a deterministic hashed tensor from golden manifest metadata."""
  name = spec_entry["name"]
  dtype_str = spec_entry.get("dtype", "float32")
  np_dt = np.float64 if dtype_str == "float64" else np.float32
  arr = prov.hashed_normal(
      f"{comp_key}/{role}/{name}",
      tuple(spec_entry["shape"]),
      mean=float(spec_entry["mean"]),
      std=float(spec_entry["std"]),
      dtype=np_dt,
  )
  if spec_entry.get("round_to") == "bfloat16":
    arr = arr.astype(ml_dtypes.bfloat16).astype(np_dt)
  return arr


def _load_component_bundle(
    comp_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
  """Loads params, buffers, inputs, and golden outputs/grads for `comp_key`."""
  manifest = _load_manifest()
  npz = _load_npz()
  comp = manifest["components"][comp_key]
  params = {p["name"]: _rebuild_tensor(comp_key, "param", p) for p in comp.get("params", [])}
  buffers = {b["name"]: _rebuild_tensor(comp_key, "buffer", b) for b in comp.get("buffers", [])}
  inputs = {i["name"]: _rebuild_tensor(comp_key, "input", i) for i in comp.get("inputs", [])}
  dtype_str = comp.get("dtype", "float32")
  np_dt = np.float64 if dtype_str == "float64" else np.float32
  int_outs = set(comp.get("integer_outputs", []))
  cots = {
      n: prov.hashed_normal(f"{comp_key}/cotangent/{n}", tuple(sh), mean=0.0, std=1.0, dtype=np_dt)
      for n, sh in comp.get("outputs", {}).items()
      if n not in int_outs
  }
  refs = {k[len(comp_key) + 1 :]: v for k, v in npz.items() if k.startswith(f"{comp_key}/")}
  return params, buffers, inputs, cots | refs


def _make_ergo_cfg(hf_dict: Mapping[str, Any], dtype_str: str) -> m3_ergo.ErgoConfig:
  return m3_ergo.ErgoConfig.from_config(
      hf_dict,
      dtype=dtype_str,
      weight_dtype=dtype_str,
      sparse_matmul=False,
      use_tokamax_gmm=False,
      use_gmm_v2=False,
      scan_layers=True,
      float32_logits=not (dtype_str == "float32" and jax.default_backend() == "tpu"),
  )


def _assign_attn_params(attn: m3_ergo.ErgoAttention, params: Mapping[str, np.ndarray], pfx: str, dt: Any) -> None:
  qkv = params[f"{pfx}qkv_proj.weight"]
  q_dim = attn.num_heads * attn.head_dim
  kv_dim = attn.num_kv_heads * attn.head_dim
  attn.q_proj.kernel[...] = jnp.asarray(qkv[:q_dim].T, dtype=dt)
  attn.k_proj.kernel[...] = jnp.asarray(qkv[q_dim : q_dim + kv_dim].T, dtype=dt)
  attn.v_proj.kernel[...] = jnp.asarray(qkv[q_dim + kv_dim :].T, dtype=dt)
  attn.o_proj.kernel[...] = jnp.asarray(params[f"{pfx}o_proj.weight"].T, dtype=dt)
  attn.q_norm.weight[...] = jnp.asarray(params[f"{pfx}q_norm.weight"], dtype=dt)
  attn.k_norm.weight[...] = jnp.asarray(params[f"{pfx}k_norm.weight"], dtype=dt)


def _extract_attn_grads(attn_grad: m3_ergo.ErgoAttention, pfx: str) -> dict[str, np.ndarray]:
  q_g = np.asarray(attn_grad.q_proj.kernel[...]).T
  k_g = np.asarray(attn_grad.k_proj.kernel[...]).T
  v_g = np.asarray(attn_grad.v_proj.kernel[...]).T
  return {
      f"{pfx}qkv_proj.weight": np.concatenate([q_g, k_g, v_g], axis=0),
      f"{pfx}o_proj.weight": np.asarray(attn_grad.o_proj.kernel[...]).T,
      f"{pfx}q_norm.weight": np.asarray(attn_grad.q_norm.weight[...]),
      f"{pfx}k_norm.weight": np.asarray(attn_grad.k_norm.weight[...]),
  }


def _assign_moe_params(
    moe: m3_ergo.ErgoMoE, params: Mapping[str, np.ndarray], buffers: Mapping[str, np.ndarray], pfx: str, dt: Any
) -> None:
  """Assigns HF MoE weights and router bias to `ErgoMoE`."""
  moe.experts.up_proj[...] = jnp.asarray(params[f"{pfx}experts.up_proj"], dtype=dt)
  moe.experts.down_proj[...] = jnp.asarray(params[f"{pfx}experts.down_proj"], dtype=dt)
  moe.experts.post_expert_norm[...] = jnp.asarray(params[f"{pfx}experts.post_expert_norm.weight"], dtype=dt)
  moe.gate.linear.kernel[...] = jnp.asarray(params[f"{pfx}gate.linear.weight"].T, dtype=dt)
  moe.gate.e_score_correction_bias[...] = jnp.asarray(buffers[f"{pfx}gate.e_score_correction_bias"], dtype=dt)
  moe.shared_experts.up_proj.kernel[...] = jnp.asarray(params[f"{pfx}shared_experts.up_proj.weight"].T, dtype=dt)
  moe.shared_experts.down_proj.kernel[...] = jnp.asarray(params[f"{pfx}shared_experts.down_proj.weight"].T, dtype=dt)
  moe.shared_experts.norm.weight[...] = jnp.asarray(params[f"{pfx}shared_experts.norm.weight"], dtype=dt)


def _extract_moe_grads(moe_grad: m3_ergo.ErgoMoE, pfx: str) -> dict[str, np.ndarray]:
  return {
      f"{pfx}experts.up_proj": np.asarray(moe_grad.experts.up_proj[...]),
      f"{pfx}experts.down_proj": np.asarray(moe_grad.experts.down_proj[...]),
      f"{pfx}experts.post_expert_norm.weight": np.asarray(moe_grad.experts.post_expert_norm[...]),
      f"{pfx}gate.linear.weight": np.asarray(moe_grad.gate.linear.kernel[...]).T,
      f"{pfx}shared_experts.up_proj.weight": np.asarray(moe_grad.shared_experts.up_proj.kernel[...]).T,
      f"{pfx}shared_experts.down_proj.weight": np.asarray(moe_grad.shared_experts.down_proj.kernel[...]).T,
      f"{pfx}shared_experts.norm.weight": np.asarray(moe_grad.shared_experts.norm.weight[...]),
  }


_DEC_NORMS_AND_GATES = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "attention_residual_gate",
    "feedforward_residual_gate",
)


def _assign_decoder_layer_params(
    layer: m3_ergo.ErgoDecoderLayer, params: Mapping[str, np.ndarray], buffers: Mapping[str, np.ndarray], dt: Any
) -> None:
  """Assigns HF decoder layer weights and buffers to `ErgoDecoderLayer`."""
  _assign_attn_params(layer.self_attn, params, "self_attn.", dt)
  for attr in _DEC_NORMS_AND_GATES:
    getattr(layer, attr).weight[...] = jnp.asarray(params[f"{attr}.weight"], dtype=dt)
  if isinstance(layer.mlp, m3_ergo.ErgoMLP):
    layer.mlp.up_proj.kernel[...] = jnp.asarray(params["mlp.up_proj.weight"].T, dtype=dt)
    layer.mlp.down_proj.kernel[...] = jnp.asarray(params["mlp.down_proj.weight"].T, dtype=dt)
  else:
    _assign_moe_params(layer.mlp, params, buffers, "mlp.", dt)


def _extract_decoder_layer_grads(layer_grad: m3_ergo.ErgoDecoderLayer) -> dict[str, np.ndarray]:
  """Extracts HF-keyed parameter gradients from an `ErgoDecoderLayer` grad tree."""
  grads = _extract_attn_grads(layer_grad.self_attn, "self_attn.")
  for attr in _DEC_NORMS_AND_GATES:
    grads[f"{attr}.weight"] = np.asarray(getattr(layer_grad, attr).weight[...])
  if "up_proj" in layer_grad.mlp:
    grads["mlp.up_proj.weight"] = np.asarray(layer_grad.mlp.up_proj.kernel[...]).T
    grads["mlp.down_proj.weight"] = np.asarray(layer_grad.mlp.down_proj.kernel[...]).T
  else:
    grads.update(_extract_moe_grads(layer_grad.mlp, "mlp."))
  return grads


def _canonicalize_topk(weights: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  order = np.argsort(indices, axis=-1)
  return np.take_along_axis(weights, order, axis=-1), np.take_along_axis(indices, order, axis=-1)


@dataclasses.dataclass(frozen=True)
class _M3DisabledConfig:
  use_m3_model: bool = False


def _assign_full_model_hf_weights(
    model: m3_ergo.ErgoModel, params: Mapping[str, np.ndarray], buffers: Mapping[str, np.ndarray], dt: Any
) -> None:
  """Assigns golden HF weights into unscanned `ErgoModel` blocks."""
  model.embed_tokens.embedding[...] = jnp.asarray(params["model.embed_tokens.weight"], dtype=dt)
  model.norm.weight[...] = jnp.asarray(params["model.norm.weight"], dtype=dt)
  assert model.lm_head is not None
  model.lm_head.kernel[...] = jnp.asarray(params["lm_head.weight"].T, dtype=dt)
  for idx, slot in enumerate(s for b in model.blocks.layers for s in b.slots):
    pfx = f"model.layers.{idx}."
    _assign_decoder_layer_params(
        slot,
        {k[len(pfx) :]: v for k, v in params.items() if k.startswith(pfx)},
        {k[len(pfx) :]: v for k, v in buffers.items() if k.startswith(pfx)},
        dt,
    )


class _StackHolder(nnx.Module):
  """Owns an `nnx.Sequential` block stack for standalone infra scan/unscan tests."""

  def __init__(self, seq: nnx.Sequential):
    self.blocks = seq

  def __call__(self, carry, **kw):
    return self.blocks(carry, **kw)


class ErgoParityTest(parameterized.TestCase):
  """Verifies Ergo m3 config invariants, primitives, attention, and parity."""

  _fm_ref_cache: dict[bool, tuple[Any, ...]] = {}

  @classmethod
  def tearDownClass(cls) -> None:
    cls._fm_ref_cache.clear()
    super().tearDownClass()

  def _assert_close(self, cand: Any, ref: np.ndarray, tol: prov.Tolerance, label: str) -> None:
    ok, metrics = prov.compare(np.asarray(cand), ref, tol)
    self.assertTrue(ok, f"{label} failed parity: metrics={metrics}, tol={tol}")

  def _verify_rmsnorm(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies ErgoRMSNorm forward and backward parity."""
    comp = f"{prefix}rmsnorm"
    params, _, inputs, data = _load_component_bundle(comp)
    x = jnp.asarray(inputs["x"], dtype=dt)
    cot = jnp.asarray(data["y"], dtype=dt)

    def loss_fn(m: m3_ergo.ErgoRMSNorm, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
      y = m(x_in)
      return jnp.sum(y * cot), y

    with jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])):
      mod = m3_ergo.ErgoRMSNorm(hf_dict["hidden_size"], eps=hf_dict["rms_norm_eps"], param_dtype=dt)
      mod.weight[...] = jnp.asarray(params["weight"], dtype=dt)
      ((_, y_out), (m_grad, x_grad)) = nnx.jit(nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(mod, x)
    self._assert_close(y_out, data["out/y"], tol, f"{comp}/out/y")
    self._assert_close(m_grad.weight[...], data["grad/param/weight"], tol, f"{comp}/grad/weight")
    self._assert_close(x_grad, data["grad/input/x"], tol, f"{comp}/grad/x")

  def _verify_residual_gate(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies ErgoResidualGate norm preservation and forward/backward parity."""
    comp = f"{prefix}residual_gate"
    params, _, inputs, data = _load_component_bundle(comp)
    cfg = _make_ergo_cfg(hf_dict, "float64" if dt == jnp.float64 else "float32")
    h = jnp.asarray(inputs["hidden"], dtype=dt)
    r = jnp.asarray(inputs["residual"], dtype=dt)
    ones = jnp.ones((cfg.hidden_size,), dtype=dt)
    zeros = jnp.zeros((cfg.hidden_size,), dtype=dt)

    def loss_fn(
        m: m3_ergo.ErgoResidualGate, h_in: jax.Array, r_in: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
      out = m(h_in, r_in)
      b_gate = m(ones, zeros)
      r_gate = m(zeros, ones)
      loss = (
          jnp.sum(out * jnp.asarray(data["out"], dtype=dt))
          + jnp.sum(b_gate * jnp.asarray(data["branch_gate"], dtype=dt))
          + jnp.sum(r_gate * jnp.asarray(data["residual_gate"], dtype=dt))
      )
      return loss, (out, b_gate, r_gate)

    with jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])):
      mod = m3_ergo.ErgoResidualGate(cfg.hidden_size, param_dtype=dt)
      mod.weight[...] = jnp.asarray(params["weight"], dtype=dt)
      ((_, (out, bg, rg)), (m_grad, h_grad, r_grad)) = nnx.jit(
          nnx.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)
      )(mod, h, r)
      if dt == jnp.float32:
        ones_bf16 = jnp.ones((1, cfg.hidden_size), jnp.bfloat16)
        self.assertEqual(mod(ones_bf16, ones_bf16).dtype, jnp.float32)
    self._assert_close(out, data["out/out"], tol, f"{comp}/out")
    self._assert_close(bg, data["out/branch_gate"], tol, f"{comp}/branch_gate")
    self._assert_close(rg, data["out/residual_gate"], tol, f"{comp}/residual_gate")
    np.testing.assert_allclose(
        np.square(np.asarray(bg)) + np.square(np.asarray(rg)), 1.0, atol=1e-6 if dt == jnp.float32 else 1e-14
    )
    self._assert_close(m_grad.weight[...], data["grad/param/weight"], tol, f"{comp}/grad/weight")
    self._assert_close(h_grad, data["grad/input/hidden"], tol, f"{comp}/grad/hidden")
    self._assert_close(r_grad, data["grad/input/residual"], tol, f"{comp}/grad/residual")

  def _verify_rope_tables(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies interleaved RoPE cos/sin tables including 1M context positions."""
    manifest = _load_manifest()
    npz = _load_npz()
    tbl_comp = f"{prefix}rope_tables"
    inv_dt = jnp.float64 if dt == jnp.float64 else jnp.float32
    inv_freq = m3_ergo.compute_ergo_inv_freq(hf_dict["head_dim"], hf_dict["rope_theta"], dtype=inv_dt)
    self._assert_close(inv_freq, npz[f"{tbl_comp}/out/inv_freq"], tol, f"{tbl_comp}/inv_freq")
    for idx, (start, stop) in enumerate(manifest["components"][tbl_comp]["position_ranges"]):
      pos = jnp.arange(start, stop, dtype=jnp.int32)[None, :]
      cos, sin = m3_ergo.compute_ergo_rope_tables(pos, inv_freq, dt)
      self._assert_close(cos, npz[f"{tbl_comp}/out/cos_{idx}"], tol, f"{tbl_comp}/cos_{idx}")
      self._assert_close(sin, npz[f"{tbl_comp}/out/sin_{idx}"], tol, f"{tbl_comp}/sin_{idx}")

  def _verify_rope(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies interleaved RoPE cos/sin tables (including 1M ctx) and apply grads."""
    self._verify_rope_tables(prefix, hf_dict, dt, tol)
    manifest = _load_manifest()
    inv_dt = jnp.float64 if dt == jnp.float64 else jnp.float32
    inv_freq = m3_ergo.compute_ergo_inv_freq(hf_dict["head_dim"], hf_dict["rope_theta"], dtype=inv_dt)
    app_comp = f"{prefix}rope_apply"
    _, _, inputs, data = _load_component_bundle(app_comp)
    pos_ids = jnp.asarray(manifest["components"][app_comp]["position_ids"], dtype=jnp.int32)
    # Golden q/k are (B, H, S, D); ErgoAttention uses (B, S, H, D).
    q = jnp.asarray(np.swapaxes(inputs["q"], 1, 2), dtype=dt)
    k = jnp.asarray(np.swapaxes(inputs["k"], 1, 2), dtype=dt)
    cot_q = jnp.asarray(np.swapaxes(data["q_rot"], 1, 2), dtype=dt)
    cot_k = jnp.asarray(np.swapaxes(data["k_rot"], 1, 2), dtype=dt)
    cos, sin = m3_ergo.compute_ergo_rope_tables(pos_ids, inv_freq, dt)

    def loss_fn(q_in: jax.Array, k_in: jax.Array) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
      qr, kr = m3_ergo.apply_ergo_rotary_pos_emb(q_in, k_in, cos, sin)
      return jnp.sum(qr * cot_q) + jnp.sum(kr * cot_k), (qr, kr)

    ((_, (qr, kr)), (gq, gk)) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(q, k)
    self._assert_close(np.swapaxes(qr, 1, 2), data["out/q_rot"], tol, f"{app_comp}/q_rot")
    self._assert_close(np.swapaxes(kr, 1, 2), data["out/k_rot"], tol, f"{app_comp}/k_rot")
    self._assert_close(np.swapaxes(gq, 1, 2), data["grad/input/q"], tol, f"{app_comp}/grad/q")
    self._assert_close(np.swapaxes(gk, 1, 2), data["grad/input/k"], tol, f"{app_comp}/grad/k")

  def _verify_attention_and_packed(
      self, prefix: str, kind: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance
  ) -> None:
    """Verifies ErgoAttention forward/grads and packed multi-doc padding isolation."""
    comp = f"{prefix}attn_{kind}"
    manifest = _load_manifest()
    layer_idx = int(manifest["components"][comp]["layer_idx"])
    params, _, inputs, data = _load_component_bundle(comp)
    cfg = _make_ergo_cfg(hf_dict, "float64" if dt == jnp.float64 else "float32")
    hidden = jnp.asarray(inputs["hidden"], dtype=dt)
    cot = jnp.asarray(data["out"], dtype=dt)

    def loss_fn(m: m3_ergo.ErgoAttention, h_in: jax.Array) -> tuple[jax.Array, jax.Array]:
      out, _ = m(h_in)
      return jnp.sum(out * cot), out

    packed_comp = f"{prefix}packed_{kind}"
    packed_spec = manifest["components"][packed_comp]
    npz = _load_npz()
    h_packed_np = prov.hashed_normal(
        packed_spec["input_key"],
        tuple(packed_spec["inputs"][0]["shape"]),
        mean=0.0,
        std=1.0,
        dtype=np.float64 if dt == jnp.float64 else np.float32,
    )
    seg_ids = jnp.asarray([packed_spec["segment_ids"]], dtype=jnp.int32)
    pos_np = np.zeros_like(packed_spec["segment_ids"], dtype=np.int32)
    for start, stop in packed_spec["docs"]:
      pos_np[start:stop] = np.arange(stop - start, dtype=np.int32)
    positions = jnp.asarray([pos_np], dtype=jnp.int32)
    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      mod = m3_ergo.ErgoAttention(cfg, layer_idx, rngs=nnx.Rngs(0))
      _assign_attn_params(mod, params, "", dt)
      ((_, out_val), (m_grad, h_grad)) = nnx.jit(nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(mod, hidden)
      packed_out, _ = nnx.jit(lambda m, h, p, s: m(h, positions=p, segment_ids=s))(
          mod, jnp.asarray(h_packed_np, dtype=dt), positions, seg_ids
      )
    self._assert_close(out_val, data["out/out"], tol, f"{comp}/out")
    self._assert_close(h_grad, data["grad/input/hidden"], tol, f"{comp}/grad/hidden")
    for k, g_arr in _extract_attn_grads(m_grad, "").items():
      self._assert_close(g_arr, data[f"grad/param/{k}"], tol, f"{comp}/grad/{k}")
    packed_out_np = np.asarray(packed_out)
    for doc_id, (start, stop) in enumerate(packed_spec["docs"], start=1):
      self._assert_close(
          packed_out_np[:, start:stop], npz[f"{packed_comp}/out/doc{doc_id}"], tol, f"{packed_comp}/doc{doc_id}"
      )

  def _verify_dense_mlp(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies ErgoMLP ReLU^2 forward and backward parity."""
    comp = f"{prefix}dense_mlp"
    params, _, inputs, data = _load_component_bundle(comp)
    cfg = _make_ergo_cfg(hf_dict, "float64" if dt == jnp.float64 else "float32")
    x = jnp.asarray(inputs["x"], dtype=dt)
    cot = jnp.asarray(data["y"], dtype=dt)

    def loss_fn(m: m3_ergo.ErgoMLP, x_in: jax.Array) -> tuple[jax.Array, jax.Array]:
      y = m(x_in)
      return jnp.sum(y * cot), y

    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      mod = m3_ergo.ErgoMLP(cfg, rngs=nnx.Rngs(0))
      mod.up_proj.kernel[...] = jnp.asarray(params["up_proj.weight"].T, dtype=dt)
      mod.down_proj.kernel[...] = jnp.asarray(params["down_proj.weight"].T, dtype=dt)
      ((_, y_out), (m_grad, x_grad)) = nnx.jit(nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(mod, x)
    self._assert_close(y_out, data["out/y"], tol, f"{comp}/y")
    self._assert_close(m_grad.up_proj.kernel[...].T, data["grad/param/up_proj.weight"], tol, f"{comp}/grad/up")
    self._assert_close(m_grad.down_proj.kernel[...].T, data["grad/param/down_proj.weight"], tol, f"{comp}/grad/down")
    self._assert_close(x_grad, data["grad/input/x"], tol, f"{comp}/grad/x")

  def test_ergo_config_sentinels_and_validation(self):
    full = m3_ergo.ErgoConfig()
    self.assertEqual((full.vocab_size, full.hidden_size, full.num_hidden_layers), (262144, 8192, 64))
    self.assertEqual((full.num_attention_heads, full.num_key_value_heads, full.head_dim), (64, 8, 128))
    self.assertEqual((full.num_experts, full.num_experts_per_tok, full.sliding_window), (256, 8, 512))
    self.assertEqual((full.global_attention_every_n_layers, full.rms_norm_eps, full.rope_theta), (4, 1e-12, 1000000.0))

    mini = _make_ergo_cfg(prov.MINI_HF_CONFIG, "bfloat16")
    self.assertEqual((mini.hidden_size, mini.num_hidden_layers, mini.shared_intermediate_size), (256, 12, 256))
    self.assertEqual((mini.sliding_window, mini.dtype, mini.weight_dtype), (16, "bfloat16", "bfloat16"))
    self.assertEqual([mini.is_dense_layer(i) for i in range(12)], [i == 0 for i in range(12)])
    self.assertEqual([mini.is_sliding_layer(i) for i in range(12)], [i not in (3, 7, 11) for i in range(12)])

    direct = m3_ergo.ErgoConfig(dtype="bf16", weight_dtype="fp16")
    self.assertEqual((direct.dtype, direct.weight_dtype), ("bfloat16", "float16"))
    self.assertEqual(m3_ergo.ErgoConfig.from_config(direct, dtype="f16").dtype, "float16")
    comp = m3_ergo.ErgoConfig.from_hf_config_json({**prov.COMPONENT_HF_CONFIG, "dtype": "bf16", "weight_dtype": "fp64"})
    self.assertEqual((comp.dtype, comp.weight_dtype), ("bfloat16", "float64"))
    overridden = m3_ergo.ErgoConfig.from_config(prov.COMPONENT_HF_CONFIG, dtype="bf16", weight_dtype="f16")
    self.assertEqual((overridden.dtype, overridden.weight_dtype), ("bfloat16", "float16"))
    comp_f32 = m3_ergo.ErgoConfig.from_config({**prov.COMPONENT_HF_CONFIG, "torch_dtype": "fp32"})
    self.assertEqual((comp_f32.dtype, comp_f32.weight_dtype), ("float32", "float32"))
    self.assertEqual(
        m3_ergo.ErgoConfig.from_maxtext_config(prov.COMPONENT_HF_CONFIG, remat_policy="FULL").remat_policy,
        "full",
    )
    with self.assertRaisesRegex(ValueError, "Ergo requires use_m3_model=True"):
      m3_ergo.ErgoConfig.from_config(_M3DisabledConfig())
    with self.assertRaisesRegex(ValueError, "Ergo requires use_m3_model=True"):
      m3_ergo.ErgoConfig.from_config({**prov.COMPONENT_HF_CONFIG, "use_m3_model": False})
    with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
      m3_ergo.ErgoConfig(dtype="not_a_dtype")

    base_sentinel_cfg = {**prov.MINI_HF_CONFIG, "sliding_window_size": 0, "inhomogeneous_layer_cycle_interval": 1}
    for k in ("sliding_window", "local_attention_window", "global_attention_every_n_layers"):
      base_sentinel_cfg.pop(k, None)
    resolved = m3_ergo.ErgoConfig.from_config(base_sentinel_cfg)
    self.assertEqual((resolved.sliding_window, resolved.global_attention_every_n_layers), (512, 4))

    clean_base = {
        k: v
        for k, v in prov.MINI_HF_CONFIG.items()
        if k
        not in (
            "local_attention_window",
            "sliding_window",
            "sliding_window_size",
            "global_attention_every_n_layers",
            "inhomogeneous_layer_cycle_interval",
        )
    }
    no_head_dim_base = {k: v for k, v in clean_base.items() if k != "head_dim"}
    with self.assertRaisesRegex(ValueError, "hidden_size"):
      m3_ergo.ErgoConfig.from_config({**no_head_dim_base, "hidden_size": 250})
    for bad_override, err_regex in (
        ({"sliding_window": 0}, "sliding_window"),
        ({"local_attention_window": -1}, "sliding_window"),
        ({"sliding_window_size": -2}, "sliding_window"),
        ({"global_attention_every_n_layers": 0}, "global_attention_every_n_layers"),
        ({"inhomogeneous_layer_cycle_interval": -2}, "global_attention_every_n_layers"),
        ({"num_hidden_layers": 6}, "num_hidden_layers"),
        ({"num_dense_blocks": 2}, "num_dense_blocks"),
        ({"remat_policy": "bad_policy"}, "remat_policy"),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps"),
        ({"head_dim": 15}, "head_dim"),
        ({"dtype": "unknown_dt"}, "Unsupported dtype"),
        ({"hidden_size": 250, "head_dim": 0}, "hidden_size"),
    ):
      with self.assertRaisesRegex(ValueError, err_regex, msg=f"Expected ValueError for {bad_override}"):
        m3_ergo.ErgoConfig.from_config({**clean_base, **bad_override})

  def test_primitives_rope_and_dense_mlp_parity(self):
    with _x64_enabled(True):
      self._verify_rope("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)
      if jax.default_backend() != "tpu":
        self._verify_rope_tables("f64_", prov.F64_HF_CONFIG, jnp.float64, _F64_TOL)
    with _x64_enabled(False):
      self._verify_rope_tables("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)
      self._verify_rmsnorm("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)
      self._verify_residual_gate("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)
      self._verify_dense_mlp("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)

  def test_mlp_explicit_unaligned_sharding_parity(self):
    cfg = _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32")
    x = jnp.asarray(np.random.default_rng(7).standard_normal((3, 1, cfg.hidden_size)), dtype=jnp.float32)
    with jax.default_matmul_precision("highest"):
      with jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])):
        ref_mlp = m3_ergo.ErgoMLP(cfg, rngs=nnx.Rngs(0))
        ref_out = np.asarray(ref_mlp(x))
      with jax.set_mesh(m3_sharding.create_mesh(ici={"fsdp": 2, "context": 2}, devices=jax.devices()[:4], explicit=True)):
        mlp = m3_ergo.ErgoMLP(cfg, rngs=nnx.Rngs(0))
        for proj in ("up_proj", "down_proj"):
          p = getattr(mlp, proj).kernel
          p[...] = jax.device_put(getattr(ref_mlp, proj).kernel[...], p.sharding)
        np.testing.assert_allclose(np.asarray(nnx.jit(lambda m, h: m(h))(mlp, x)), ref_out, atol=1e-5, rtol=1e-5)

  def test_primitives_negative_controls(self):
    # 1. Perturbing RMSNorm eps (1e-5 instead of 1e-12) must fail.
    params, _, inputs, _ = _load_component_bundle("rmsnorm")
    tiny_x = jnp.asarray(inputs["x"] * 1e-3, dtype=jnp.float32)
    with jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])):
      bad_norm = m3_ergo.ErgoRMSNorm(prov.COMPONENT_HF_CONFIG["hidden_size"], eps=1e-5, param_dtype=jnp.float32)
      bad_norm.weight[...] = jnp.asarray(params["weight"], dtype=jnp.float32)
      good_norm = m3_ergo.ErgoRMSNorm(prov.COMPONENT_HF_CONFIG["hidden_size"], eps=1e-12, param_dtype=jnp.float32)
      good_norm.weight[...] = jnp.asarray(params["weight"], dtype=jnp.float32)
      self.assertGreater(float(jnp.max(jnp.abs(bad_norm(tiny_x) - good_norm(tiny_x)))), 1e-2)
      # 2. Perturbing ErgoResidualGate weight sign must fail residual_gate parity.
      g_params, _, g_in, g_data = _load_component_bundle("residual_gate")
      bad_gate = m3_ergo.ErgoResidualGate(prov.COMPONENT_HF_CONFIG["hidden_size"], param_dtype=jnp.float32)
      bad_gate.weight[...] = -jnp.asarray(g_params["weight"], dtype=jnp.float32)
      bad_g_out = bad_gate(jnp.asarray(g_in["hidden"], jnp.float32), jnp.asarray(g_in["residual"], jnp.float32))
      self.assertFalse(prov.compare(np.asarray(bad_g_out), g_data["out/out"], _F32_TOL)[0])

    # 3. Perturbing apply_ergo_rotary_pos_emb (negated sin and split-half vs interleaved) must fail parity.
    manifest = _load_manifest()
    _, _, r_in, r_data = _load_component_bundle("rope_apply")
    inv_freq = m3_ergo.compute_ergo_inv_freq(prov.COMPONENT_HF_CONFIG["head_dim"], prov.COMPONENT_HF_CONFIG["rope_theta"])
    pos_ids = jnp.asarray(manifest["components"]["rope_apply"]["position_ids"], dtype=jnp.int32)
    cos, sin = m3_ergo.compute_ergo_rope_tables(pos_ids, inv_freq, jnp.float32)
    q = jnp.asarray(np.swapaxes(r_in["q"], 1, 2), dtype=jnp.float32)
    k = jnp.asarray(np.swapaxes(r_in["k"], 1, 2), dtype=jnp.float32)
    bad_qr, _ = m3_ergo.apply_ergo_rotary_pos_emb(q, k, cos, -sin)
    self.assertFalse(prov.compare(np.swapaxes(bad_qr, 1, 2), r_data["out/q_rot"], _F32_TOL)[0])
    half = q.shape[-1] // 2
    split_rot = jnp.concatenate([-q[..., half:], q[..., :half]], axis=-1)
    self.assertGreater(float(jnp.max(jnp.abs(m3_ergo.rotate_half_interleaved(q) - split_rot))), 1e-2)

  def _verify_decoder_layer(self, suffix: str) -> None:
    """Verifies ErgoDecoderLayer forward and backward float32 parity."""
    comp = f"decoder_layer_{suffix}"
    layer_idx = int(_load_manifest()["components"][comp]["layer_idx"])
    params, buffers, inputs, data = _load_component_bundle(comp)
    cfg = _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32")
    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      layer = m3_ergo.ErgoDecoderLayer(cfg, layer_idx, rngs=nnx.Rngs(0))
      _assign_decoder_layer_params(layer, params, buffers, jnp.float32)
      hidden = jnp.asarray(inputs["hidden"], dtype=jnp.float32)
      cot = jnp.asarray(data["out"], dtype=jnp.float32)

      def loss_fn(ly, h_in):
        out = ly(h_in)[0]
        return jnp.sum(out * cot), out

      ((_, out_val), (ly_grad, h_grad)) = nnx.jit(nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(
          layer, hidden
      )
    self._assert_close(out_val, data["out/out"], _F32_TOL, f"{comp}/out")
    self._assert_close(h_grad, data["grad/input/hidden"], _F32_TOL, f"{comp}/grad/hidden")
    for k, g_arr in _extract_decoder_layer_grads(ly_grad).items():
      self._assert_close(g_arr, data[f"grad/param/{k}"], _F32_TOL, f"{comp}/grad/{k}")

  def _verify_moe_block(self, prefix: str, hf_dict: Mapping[str, Any], dt: Any, tol: prov.Tolerance) -> None:
    """Verifies ErgoMoE forward, grads, and router diagnostics parity."""
    comp = f"{prefix}moe_block"
    params, buffers, inputs, data = _load_component_bundle(comp)
    cfg = _make_ergo_cfg(hf_dict, "float64" if dt == jnp.float64 else "float32")
    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      mod = m3_ergo.ErgoMoE(cfg, rngs=nnx.Rngs(0))
      _assign_moe_params(mod, params, buffers, "", dt)
      x, cot = jnp.asarray(inputs["x"], dtype=dt), jnp.asarray(data["y"], dtype=dt)

      def loss_fn(m: m3_ergo.ErgoMoE, x_in: jax.Array):
        y, stats = m(x_in, return_router_stats=True)
        return jnp.sum(y * cot), (y, stats)

      ((_, (y_out, (r_log, r_w, r_idx))), (m_grad, x_grad)) = nnx.jit(
          nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
      )(mod, x)
    self._assert_close(y_out, data["out/y"], tol, f"{comp}/y")
    self._assert_close(x_grad, data["grad/input/x"], tol, f"{comp}/grad/x")
    for k, g_arr in _extract_moe_grads(m_grad, "").items():
      self._assert_close(g_arr, data[f"grad/param/{k}"], tol, f"{comp}/grad/{k}")
    if "diag/router_logits" in data:
      cw, ci = _canonicalize_topk(
          np.asarray(r_w).reshape(-1, cfg.num_experts_per_tok), np.asarray(r_idx).reshape(-1, cfg.num_experts_per_tok)
      )
      self._assert_close(r_log.reshape(-1, cfg.num_experts), data["diag/router_logits"], tol, f"{comp}/diag/logits")
      self._assert_close(cw, data["diag/topk_weights"], tol, f"{comp}/diag/topk_weights")
      np.testing.assert_array_equal(ci, data["diag/topk_idx"])

  def test_attention_packed_and_kv_decode_parity(self):
    with _x64_enabled(False):
      self._verify_attention_and_packed("", "sliding", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)
      self._verify_attention_and_packed("", "global", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)

    # SWA KV decode (seq=7 > sliding_window=4) + global_attention_scale=1.25 check.
    cfg_swa = dataclasses.replace(_make_ergo_cfg(prov.MINI_HF_CONFIG, "float32"), sliding_window=4)
    cfg_sc = dataclasses.replace(cfg_swa, global_attention_scale=1.25)
    x = jnp.asarray(np.random.default_rng(23).standard_normal((1, 7, cfg_swa.hidden_size)), dtype=jnp.float32)
    a_params, _, a_in, a_data = _load_component_bundle("attn_sliding")
    bad_cfg = dataclasses.replace(_make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32"), sliding_window=1024)
    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      attn = m3_ergo.ErgoAttention(cfg_swa, layer_idx=0, rngs=nnx.Rngs(0))
      self.assertTrue(attn.is_sliding)
      full_out, _ = attn(x)
      kv_full = m3_ergo.init_kv_cache(cfg_swa, 1, 8, dtype=jnp.float32)
      prefill_out, kv = attn(x[:, :4], layer_kv_cache=(kv_full.k_cache[0], kv_full.v_cache[0]), cache_position=0)
      np.testing.assert_allclose(np.asarray(prefill_out), np.asarray(full_out[:, :4]), atol=1e-5, rtol=1e-5)
      for pos in range(4, 7):
        step_out, kv = attn(x[:, pos : pos + 1], layer_kv_cache=kv, cache_position=pos)
        np.testing.assert_allclose(np.asarray(step_out), np.asarray(full_out[:, pos : pos + 1]), atol=1e-5, rtol=1e-5)

      ag0 = m3_ergo.ErgoAttention(cfg_swa, 3, rngs=nnx.Rngs(1))
      ag1 = m3_ergo.ErgoAttention(cfg_sc, 3, rngs=nnx.Rngs(1))
      og0, _ = ag0(x)
      og1, _ = ag1(x)
      self.assertGreater(float(jnp.max(jnp.abs(og1 - og0))), 1e-3)
      q_r = ag1.q_norm(ag1.q_proj(x).reshape(1, 7, cfg_sc.num_attention_heads, cfg_sc.head_dim))
      k_r = ag1.k_norm(ag1.k_proj(x).reshape(1, 7, cfg_sc.num_key_value_heads, cfg_sc.head_dim))
      v_r = ag1.v_proj(x).reshape(1, 7, cfg_sc.num_key_value_heads, cfg_sc.head_dim)
      sc = 1.25 / math.sqrt(cfg_sc.head_dim)
      scores = jnp.einsum("bthd,bshd->bhts", q_r, k_r.repeat(q_r.shape[2] // k_r.shape[2], axis=2)) * sc
      causal = jnp.tril(jnp.ones((7, 7), dtype=jnp.bool_))
      probs = jax.nn.softmax(jnp.where(causal[None, None, :, :], scores, -1e10), axis=-1)
      ref_ctx = jnp.einsum("bhts,bshd->bthd", probs, v_r.repeat(q_r.shape[2] // v_r.shape[2], axis=2))
      ref_og1 = ag1.o_proj(ref_ctx.reshape(1, 7, cfg_sc.num_attention_heads * cfg_sc.head_dim))
      np.testing.assert_allclose(np.asarray(og1), np.asarray(ref_og1), atol=1e-5, rtol=1e-5)

      # Disabling sliding window on sliding layer must fail attn_sliding parity.
      bad_attn = m3_ergo.ErgoAttention(bad_cfg, layer_idx=0, rngs=nnx.Rngs(0))
      _assign_attn_params(bad_attn, a_params, "", jnp.float32)
      bad_out, _ = bad_attn(jnp.asarray(a_in["hidden"], dtype=jnp.float32))
      self.assertFalse(prov.compare(np.asarray(bad_out), a_data["out/out"], _F32_TOL)[0])

  def test_attention_explicit_sharding_kv_and_fail_closed(self):
    cfg = dataclasses.replace(_make_ergo_cfg(prov.MINI_HF_CONFIG, "float32"), sliding_window=4)
    rng = np.random.default_rng(41)
    x = jnp.asarray(rng.standard_normal((2, 9, cfg.hidden_size)), dtype=jnp.float32)
    x3 = jnp.concatenate([x, x[:1]], axis=0)
    cot = jnp.asarray(rng.standard_normal(x.shape), dtype=jnp.float32)
    one_dev_mesh = m3_sharding.create_mesh(devices=jax.devices()[:1])

    def _loss(m: m3_ergo.ErgoAttention, h: jax.Array) -> tuple[jax.Array, jax.Array]:
      y, _ = m(h)
      return jnp.sum(y * cot), y

    with jax.default_matmul_precision("highest"):
      with jax.sharding.set_mesh(one_dev_mesh):
        ref_attn = m3_ergo.ErgoAttention(cfg, layer_idx=0, rngs=nnx.Rngs(3))
        ((_, ref_out), (ref_mg, ref_xg)) = nnx.jit(nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(ref_attn, x)
        ref_out_np = np.asarray(ref_out)
        ref_grads = _extract_attn_grads(ref_mg, "")
        ref3_np = np.concatenate([ref_out_np, ref_out_np[:1]], axis=0)
      for ici, explicit, exp_kv in (
          ({"fsdp": 2, "tensor": 2}, True, jax.sharding.PartitionSpec("fsdp", None, "tensor", None)),
          ({"fsdp": 2, "context": 2}, True, jax.sharding.PartitionSpec("fsdp", None, None, None)),
          ({"fsdp": 2, "context": 2}, False, None),
      ):
        mesh = m3_sharding.create_mesh(ici=ici, devices=jax.devices()[:4], explicit=explicit)
        # Thread 4937337183: init_kv_cache inside jax.jit outside set_mesh must place cleanly on Auto & Explicit.
        kv_jit = jax.jit(lambda m=mesh: m3_ergo.init_kv_cache(cfg, 2, 16, mesh=m, sharding=ref_attn.sharding))()
        kv_eager = m3_ergo.init_kv_cache(cfg, 2, 16, mesh=mesh, sharding=ref_attn.sharding)
        if exp_kv is not None:
          self.assertEqual(kv_eager.k_cache[0].sharding.spec, exp_kv)
        else:
          self.assertTrue(kv_eager.k_cache[0].sharding.is_equivalent_to(kv_jit.k_cache[0].sharding, 4))
        self.assertEqual(kv_jit.k_cache[0].sharding.spec, exp_kv or jax.sharding.PartitionSpec("fsdp"))
        with jax.set_mesh(mesh):
          attn = m3_ergo.ErgoAttention(cfg, layer_idx=0, mesh=mesh, rngs=nnx.Rngs(3))
          for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            p = getattr(attn, attr).kernel if "proj" in attr else getattr(attn, attr).weight
            s = getattr(ref_attn, attr).kernel[...] if "proj" in attr else getattr(ref_attn, attr).weight[...]
            p[...] = jax.device_put(s, p.sharding)
          kv_all = (
              jax.jit(lambda m=mesh, s=attn.sharding: m3_ergo.init_kv_cache(cfg, 2, 16, mesh=m, sharding=s))()
              if ici == {"fsdp": 2, "tensor": 2}
              else m3_ergo.init_kv_cache(cfg, 2, 16)
          )
          kv_b3 = m3_ergo.init_kv_cache(cfg, 3, 16, mesh=mesh, sharding=attn.sharding)
          self.assertIsNone(kv_b3.k_cache[0].sharding.spec[0])
          step = nnx.jit(lambda m, h, c, p: m(h, layer_kv_cache=c, cache_position=p))
          pre_out, kv_st = step(attn, x[:, :8], (kv_all.k_cache[0], kv_all.v_cache[0]), jnp.asarray(0, jnp.int32))
          dec_out, kv_st = step(attn, x[:, 8:9], kv_st, jnp.asarray(8, jnp.int32))
          np.testing.assert_allclose(np.asarray(pre_out), ref_out_np[:, :8], atol=1e-5, rtol=1e-5)
          np.testing.assert_allclose(np.asarray(dec_out), ref_out_np[:, 8:9], atol=1e-5, rtol=1e-5)
          _, kv_b3_st = step(attn, x3[:, :8], (kv_b3.k_cache[0], kv_b3.v_cache[0]), jnp.asarray(0, jnp.int32))
          b3_dec, _ = step(attn, x3[:, 8:9], kv_b3_st, jnp.asarray(8, jnp.int32))
          np.testing.assert_allclose(np.asarray(b3_dec), ref3_np[:, 8:9], atol=1e-5, rtol=1e-5)
          if exp_kv is not None:
            self.assertEqual((kv_all.k_cache[0].sharding.spec, kv_st[0].sharding.spec), (exp_kv, exp_kv))
            c_rep = jax.device_put(
                jnp.zeros((2, 16, cfg.num_key_value_heads, cfg.head_dim), jnp.float32),
                jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
            )
            rep_pre, kv_rep = step(attn, x[:, :8], (c_rep, c_rep), jnp.asarray(0, jnp.int32))
            rep_dec, kv_rep = step(attn, x[:, 8:9], kv_rep, jnp.asarray(8, jnp.int32))
            np.testing.assert_allclose(np.asarray(rep_pre), ref_out_np[:, :8], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(rep_dec), ref_out_np[:, 8:9], atol=1e-5, rtol=1e-5)
            self.assertEqual(kv_rep[0].sharding.spec, jax.sharding.PartitionSpec(None, None, None, None))
            if ici == {"fsdp": 2, "tensor": 2}:
              ((_, nc_out), (mg, xg)) = nnx.jit(nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(attn, x)
              np.testing.assert_allclose(np.asarray(nc_out), ref_out_np, atol=1e-5, rtol=1e-5)
              np.testing.assert_allclose(np.asarray(xg), np.asarray(ref_xg), atol=1e-5, rtol=1e-5)
              for k, g in _extract_attn_grads(mg, "").items():
                np.testing.assert_allclose(g, ref_grads[k], atol=1e-5, rtol=1e-5)

      # Verify 128-token bfloat16 Splash-aligned attention forward under Explicit (fsdp=2, tensor=2).
      cfg_sp = dataclasses.replace(_make_ergo_cfg(prov.MINI_HF_CONFIG, "bfloat16"), max_target_length=128)
      x_sp = jnp.asarray(rng.standard_normal((2, 128, cfg_sp.hidden_size)), dtype=jnp.bfloat16)
      sp_mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4], explicit=True)
      with jax.set_mesh(sp_mesh):
        attn_sp = m3_ergo.ErgoAttention(cfg_sp, layer_idx=0, mesh=sp_mesh, rngs=nnx.Rngs(5))
        attn_jax = m3_ergo.ErgoAttention(
            dataclasses.replace(cfg_sp, kernel_backend="jax"), layer_idx=0, mesh=sp_mesh, rngs=nnx.Rngs(5)
        )
        if jax.default_backend() == "tpu":
          self.assertEqual(attn_sp.attention_kernel.backend, "splash")
        sp_out, _ = nnx.jit(lambda m, h: m(h))(attn_sp, x_sp)
        jx_out, _ = nnx.jit(lambda m, h: m(h))(attn_jax, x_sp)
        np.testing.assert_allclose(np.asarray(sp_out, np.float32), np.asarray(jx_out, np.float32), atol=2e-2, rtol=2e-2)

      seg = jnp.array([[1, 1, 1, 2, 2, 2, 0, 0], [1, 1, 2, 2, 2, 2, 0, 0]], dtype=jnp.int32)
      pos = jnp.array([[0, 1, 2, 0, 1, 2, 0, 0], [0, 1, 0, 1, 2, 3, 0, 0]], dtype=jnp.int32)
      with jax.sharding.set_mesh(one_dev_mesh):
        kv_small = m3_ergo.init_kv_cache(cfg, 2, 16, dtype=jnp.float32)
        with self.assertRaisesRegex(ValueError, "Packed segment_ids is unsupported with layer_kv_cache"):
          ref_attn(x[:, :8], positions=pos, segment_ids=seg, layer_kv_cache=(kv_small.k_cache[0], kv_small.v_cache[0]))
        kv_eq = m3_ergo.init_kv_cache(cfg, 2, 8, dtype=jnp.float32)
        out_eq, _ = ref_attn(
            x[:, :8], positions=pos, segment_ids=seg, layer_kv_cache=(kv_eq.k_cache[0], kv_eq.v_cache[0])
        )
        out_no_kv, _ = ref_attn(x[:, :8], positions=pos, segment_ids=seg)
        np.testing.assert_allclose(np.asarray(out_eq), np.asarray(out_no_kv), atol=1e-5, rtol=1e-5)

  def test_router_fp32_and_bf16_parity(self):
    params, buffers, inputs, data = _load_component_bundle("router")
    cfg = _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32")
    with (
        jax.default_matmul_precision("highest"),
        jax.sharding.set_mesh(m3_sharding.create_mesh(devices=jax.devices()[:1])),
    ):
      router = m3_ergo.ErgoTopkRouter(cfg, rngs=nnx.Rngs(0))
      router_bf16 = m3_ergo.ErgoTopkRouter(
          dataclasses.replace(cfg, dtype="bfloat16", weight_dtype="float32"), rngs=nnx.Rngs(0)
      )
      for r in (router, router_bf16):
        r.linear.kernel[...] = jnp.asarray(params["linear.weight"].T, dtype=jnp.float32)
        r.e_score_correction_bias[...] = jnp.asarray(buffers["e_score_correction_bias"], dtype=jnp.float32)
      logits, weights, idx = router(jnp.asarray(inputs["x"], dtype=jnp.float32))
      cw, ci = _canonicalize_topk(
          np.asarray(weights).reshape(-1, cfg.num_experts_per_tok), np.asarray(idx).reshape(-1, cfg.num_experts_per_tok)
      )
      self._assert_close(logits.reshape(-1, cfg.num_experts), data["out/router_logits"], _F32_TOL, "router/logits")
      self._assert_close(cw, data["out/topk_weights"], _F32_TOL, "router/topk_weights")
      np.testing.assert_array_equal(ci, data["out/topk_idx"])

      npz = _load_npz()
      x_bf16 = jnp.asarray(inputs["x"].astype(ml_dtypes.bfloat16), dtype=jnp.bfloat16)
      b_logits, b_weights, b_idx = router_bf16(x_bf16)
      self.assertEqual(b_logits.dtype, jnp.float32)
      bcw, bci = _canonicalize_topk(
          np.asarray(b_weights).reshape(-1, cfg.num_experts_per_tok),
          np.asarray(b_idx).reshape(-1, cfg.num_experts_per_tok),
      )
      self._assert_close(
          b_logits.reshape(-1, cfg.num_experts), npz["router_bf16/out/router_logits"], _F32_TOL, "rbf16/log"
      )
      self._assert_close(bcw, npz["router_bf16/out/topk_weights"], _F32_TOL, "rbf16/w")
      np.testing.assert_array_equal(bci, npz["router_bf16/out/topk_idx"])

      forced_idx = jnp.broadcast_to(jnp.asarray([[1, 3]], dtype=jnp.int32), b_idx.shape)
      _, f_weights, f_idx = router(x_bf16, forced_topk_indices=forced_idx)
      np.testing.assert_array_equal(np.asarray(f_idx), np.asarray(forced_idx))
      np.testing.assert_allclose(
          np.sum(np.asarray(f_weights), axis=-1),
          np.full(f_weights.shape[:-1], cfg.moe_routed_scaling_factor, dtype=np.float32),
          atol=5e-2,
          rtol=5e-2,
      )

  def test_moe_block_and_lb_loss_parity(self):
    with _x64_enabled(False):
      self._verify_moe_block("", prov.COMPONENT_HF_CONFIG, jnp.float32, _F32_TOL)

    # Sharded Explicit ErgoMoE forward/grad & 1-token decode parity across EP/TP/CP meshes.
    shd_cfg = dataclasses.replace(
        _make_ergo_cfg(prov.MINI_HF_CONFIG, "float32"), sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True
    )
    ref_cfg = _make_ergo_cfg(prov.MINI_HF_CONFIG, "float32")
    rng = np.random.default_rng(19)
    one_dev_mesh = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev_mesh):
      ref_moe = m3_ergo.ErgoMoE(ref_cfg, rngs=nnx.Rngs(11))
      ref_state = jax.tree.map(np.asarray, nnx.state(ref_moe))
    for ici, shape, check_grad in (
        ({"fsdp": 2, "expert": 2}, (4, 2), True),
        ({"fsdp": 2, "tensor": 2}, (2, 3), True),
        ({"fsdp": 2, "tensor": 2}, (2, 1), False),
        ({"fsdp": 2, "context": 2}, (2, 4), True),
        ({"fsdp": 2, "context": 2}, (2, 1), False),
        ({"tensor": 2, "context": 2}, (2, 4), True),
    ):
      x_np = rng.standard_normal((*shape, ref_cfg.hidden_size)).astype(np.float32)
      cot_np = rng.standard_normal(x_np.shape).astype(np.float32)

      def _moe_loss(m: m3_ergo.ErgoMoE, h: jax.Array, c: jax.Array):
        y = m(h)
        return jnp.sum(y * c), y

      check_2d = ici == {"fsdp": 2, "tensor": 2} and shape == (2, 3)
      x2_np = x_np.reshape(-1, ref_cfg.hidden_size)
      with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev_mesh):
        ((_, ref_y), (ref_mg, ref_xg)) = nnx.jit(nnx.value_and_grad(_moe_loss, argnums=(0, 1), has_aux=True))(
            ref_moe, jnp.asarray(x_np), jnp.asarray(cot_np)
        )
        ref_y_np, ref_xg_np, ref_grads_np = np.asarray(ref_y), np.asarray(ref_xg), _extract_moe_grads(ref_mg, "")
        y2_ref = np.asarray(nnx.jit(lambda m, h: m(h))(ref_moe, jnp.asarray(x2_np))) if check_2d else None
      mesh = m3_sharding.create_mesh(ici=ici, devices=jax.devices()[:4], explicit=True)
      with jax.default_matmul_precision("highest"), jax.set_mesh(mesh):
        exp_moe = m3_ergo.ErgoMoE(shd_cfg, rngs=nnx.Rngs(11))
        nnx.update(
            exp_moe, jax.tree.map(lambda r, p: jax.device_put(jnp.asarray(r), p.sharding), ref_state, nnx.state(exp_moe))
        )
        x_m = jax.device_put(jnp.asarray(x_np), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        cot_m = jax.device_put(jnp.asarray(cot_np), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        ((_, exp_y), (exp_mg, exp_xg)) = nnx.jit(nnx.value_and_grad(_moe_loss, argnums=(0, 1), has_aux=True))(
            exp_moe, x_m, cot_m
        )
        if check_2d:
          x2_m = jax.device_put(
              jnp.asarray(x2_np), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None))
          )
          np.testing.assert_allclose(np.asarray(nnx.jit(lambda m, h: m(h))(exp_moe, x2_m)), y2_ref, atol=1e-4, rtol=1e-4)
      np.testing.assert_allclose(np.asarray(exp_y), ref_y_np, atol=1e-4, rtol=1e-4)
      if check_grad:
        np.testing.assert_allclose(np.asarray(exp_xg), ref_xg_np, atol=1e-4, rtol=1e-4)
        for k, g in _extract_moe_grads(exp_mg, "").items():
          np.testing.assert_allclose(g, ref_grads_np[k], atol=1e-4, rtol=1e-4)

    # Load-balancing stats & mask parity under Explicit sharding (multi-layer pool + batch=None, context=2) vs NumPy.
    l_np, l2_np = rng.standard_normal((2, 4, 8)).astype(np.float32), rng.standard_normal((2, 4, 8)).astype(np.float32)
    mask_np = np.array([[True, True, False, True], [True, False, True, False]], dtype=bool)

    def _lb(logits_seq, mask=None):
      st = m3_ergo.init_moe_lb_stats(8)
      for lg in logits_seq:
        st = m3_ergo.accumulate_moe_lb_stats(st, lg, 8, 2, attention_mask=mask)
      return st, m3_ergo.finalize_moe_lb_loss(st, 8)

    for lb_ici, b_ax in (({"fsdp": 2, "context": 2}, "fsdp"), ({"tensor": 2, "context": 2}, None)):
      lb_mesh = m3_sharding.create_mesh(ici=lb_ici, devices=jax.devices()[:4], explicit=True)
      with jax.set_mesh(lb_mesh):
        spec = jax.sharding.NamedSharding(lb_mesh, jax.sharding.PartitionSpec(b_ax, "context", None))
        l_j, l2_j = jax.device_put(jnp.asarray(l_np), spec), jax.device_put(jnp.asarray(l2_np), spec)
        m_j = jax.device_put(jnp.asarray(mask_np), jax.sharding.NamedSharding(lb_mesh, jax.sharding.PartitionSpec()))
        got_nomask = jax.jit(_lb)((l_j, l2_j), None)
        got_masked = jax.jit(_lb)((l_j, l2_j), m_j)
      sigs = [1.0 / (1.0 + np.exp(-a.reshape(-1, 8))) for a in (l_np, l2_np)]
      tops = [np.argsort(-s_i, axis=-1, kind="stable")[:, :2] for s_i in sigs]
      for mask_arr, (st_got, loss_got) in (
          (np.ones(8, np.float32), got_nomask),
          (mask_np.reshape(-1).astype(np.float32), got_masked),
      ):
        cnt = sum(np.bincount(t_i.reshape(-1), weights=np.repeat(mask_arr, 2), minlength=8) for t_i in tops)
        sc_sum = sum(np.sum(s_i * mask_arr[:, None], axis=0) for s_i in sigs)
        rows = 2.0 * np.sum(mask_arr)
        for st_i, ref_i in zip(st_got, (cnt, sc_sum, rows)):
          np.testing.assert_allclose(np.asarray(st_i), ref_i, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(
            float(loss_got), float(np.sum((cnt / rows) * (sc_sum / rows)) * 8.0), atol=1e-6, rtol=1e-6
        )

    # Negative controls #4 & #5: wrong routed scaling and unit post_expert_norm must fail parity.
    m_params, m_bufs, m_in, m_data = _load_component_bundle("moe_block")
    bad_base = _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32")
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev_mesh):
      for bad_cfg, drop_norm in ((dataclasses.replace(bad_base, moe_routed_scaling_factor=1.0), False), (bad_base, True)):
        bad_moe = m3_ergo.ErgoMoE(bad_cfg, rngs=nnx.Rngs(0))
        _assign_moe_params(bad_moe, m_params, m_bufs, "", jnp.float32)
        if drop_norm:
          bad_moe.experts.post_expert_norm[...] = jnp.ones_like(bad_moe.experts.post_expert_norm[...])
        ok, _ = prov.compare(np.asarray(bad_moe(jnp.asarray(m_in["x"], dtype=jnp.float32))), m_data["out/y"], _F32_TOL)
        self.assertFalse(ok)

  @parameterized.named_parameters(("dense_s", "dense_s"), ("moe_s", "moe_s"), ("moe_g", "moe_g"))
  def test_decoder_layers_golden_parity(self, suffix: str):
    with _x64_enabled(False):
      self._verify_decoder_layer(suffix)

  def _sb_cfg(self) -> m3_ergo.ErgoConfig:
    return dataclasses.replace(
        _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32"),
        num_hidden_layers=12,
        num_dense_blocks=1,
        global_attention_every_n_layers=4,
        sliding_window=4,
    )

  def _sb_kw(self, cfg, seg_in):
    pos = jnp.broadcast_to(jnp.arange(seg_in.shape[1], dtype=jnp.int32)[None, :], seg_in.shape)
    cos, sin = m3_ergo.compute_ergo_rope_tables(
        pos, m3_ergo.compute_ergo_inv_freq(cfg.head_dim, cfg.rope_theta), jnp.float32
    )
    return {"positions": pos, "segment_ids": seg_in, "cos": cos, "sin": sin}

  def _build_sb(self, cfg, idx, m, *, state_np=None, scan=False, remat_pol=None):
    """Builds a 2-slot `ErgoSuperBlock` `nnx.Sequential` stack with optional scan/remat."""
    seed = 5 if idx[0] == 0 else 8
    mod = _StackHolder(
        nnx.Sequential(
            *[
                m3_ergo.ErgoSuperBlock(cfg, base_layer_idx=bi, num_slots=2, mesh=m, rngs=nnx.Rngs(seed + i))
                for i, bi in enumerate(idx)
            ]
        )
    )
    if state_np is not None:
      nnx.update(
          mod,
          jax.tree.map(
              lambda r, p: jax.device_put(jnp.asarray(r), p.sharding) if m.size > 1 else jnp.asarray(r),
              state_np,
              nnx.state(mod),
          ),
      )
    if scan:
      mod = m3_scan.apply_scan(mod, param_scan_axis=cfg.param_scan_axis)
    return m3_remat.apply_remat(mod, remat_pol) if remat_pol is not None else mod

  def _run_sb(self, cfg, seq_mod, h_in, seg_in, *, c_in=None):
    """Runs jitted forward or `value_and_grad` over a super-block stack."""
    b_kw = self._sb_kw(cfg, seg_in)

    def _fwd(m, h):
      h = m3_sharding.DefaultSharding().constrain(h, "decoder_in", ("batch", "norm_length", "embed"))
      co = m(m3_ergo.ErgoSuperBlockCarry(h, m3_ergo.init_moe_lb_stats(cfg.num_experts)), **b_kw)
      return co.hidden_states, m3_ergo.finalize_moe_lb_loss(co.lb_stats, cfg.num_experts)

    if c_in is None:
      return nnx.jit(_fwd)(seq_mod, h_in)

    def _loss(m, h, c):
      y, lb = _fwd(m, h)
      return jnp.mean(y * c) + 0.01 * lb, (y, lb)

    return nnx.jit(nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(seq_mod, h_in, c_in)

  def _sb_inputs(self, cfg, bsz=2):
    rng = np.random.default_rng(29)
    h_np = rng.standard_normal((bsz, 4, cfg.hidden_size)).astype(np.float32)
    return (
        h_np,
        rng.standard_normal(h_np.shape).astype(np.float32),
        np.tile(np.array([[1, 1, 2, 0], [1, 2, 2, 0]], dtype=np.int32), (bsz // 2, 1)),
    )

  @parameterized.named_parameters(("scan", False), ("remat", True))
  def test_superblock_scan_and_remat_parity(self, with_remat: bool):
    cfg = self._sb_cfg()
    h_np, cot_np, seg_np = self._sb_inputs(cfg)
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    remat_pol = m3_remat.resolve_policy(dataclasses.replace(cfg, remat_policy="full")) if with_remat else None
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      h_1, c_1, seg_1 = jnp.asarray(h_np), jnp.asarray(cot_np), jnp.asarray(seg_np)
      seq_plain = self._build_sb(cfg, (0, 4, 8), one_dev)
      plain_np = jax.tree.map(np.asarray, nnx.state(seq_plain))
      cand = self._build_sb(cfg, (0, 4, 8), one_dev, state_np=plain_np, scan=True, remat_pol=remat_pol)
      self.assertIsInstance(cand.blocks, nnx.Sequential)
      self.assertEqual((cand.blocks.layers[0].num_layers, cand.blocks.layers[1].num_layers), (1, 2))
      self.assertIsInstance(cand.blocks.layers[1], m3_scan.ScannedLayers)
      if with_remat:
        self.assertIsNotNone(cand.blocks.layers[1].remat)
      else:
        b_kw = self._sb_kw(cfg, seg_1)
        carry_1 = m3_ergo.ErgoSuperBlockCarry(h_1, m3_ergo.init_moe_lb_stats(cfg.num_experts))
        self.assertIn("scan[", str(jax.make_jaxpr(lambda m: m(carry_1, **b_kw))(cand)))
        jax.tree.map(
            lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)),
            nnx.state(m3_scan.unscan(cand, self._build_sb(cfg, (0, 4, 8), one_dev))),
            nnx.state(seq_plain),
        )
      ((_, (y_pl, lb_pl)), (g_pl, hx_pl)) = self._run_sb(cfg, seq_plain, h_1, seg_1, c_in=c_1)
      ((_, (y_c, lb_c)), (g_c, hx_c)) = self._run_sb(cfg, cand, h_1, seg_1, c_in=c_1)
      for a, b in ((y_c, y_pl), (lb_c, lb_pl), (hx_c, hx_pl)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-4, rtol=1e-4)
      g_sc = self._build_sb(cfg, (0, 4, 8), one_dev, scan=True)
      nnx.update(g_sc, g_c)
      g_un = nnx.state(m3_scan.unscan(g_sc, self._build_sb(cfg, (0, 4, 8), one_dev)), nnx.Param)
      jax.tree.map(
          lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-4, rtol=1e-4), g_un, g_pl
      )

  def test_superblock_forward_unrolled_parity(self):
    cfg = self._sb_cfg()
    h_np, _, seg_np = self._sb_inputs(cfg)
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      h_1, seg_1 = jnp.asarray(h_np), jnp.asarray(seg_np)
      b0 = m3_ergo.ErgoSuperBlock(cfg, base_layer_idx=0, mesh=one_dev, rngs=nnx.Rngs(5))
      b_kw = self._sb_kw(cfg, seg_1)
      forced_1 = jnp.zeros((2, 4, cfg.num_experts_per_tok), dtype=jnp.int32)
      c0_in = m3_ergo.ErgoSuperBlockCarry(h_1, m3_ergo.init_moe_lb_stats(cfg.num_experts))
      _, aux0 = nnx.jit(
          lambda b, c, f: b.forward_unrolled(
              c, forced_topk_indices={1: f}, return_router_diagnostics=True, layer_offset=0, **b_kw
          )
      )(b0, c0_in, forced_1)
      np.testing.assert_array_equal(np.asarray(aux0["router_topk_indices"][1]), np.asarray(forced_1))
      self.assertEqual(sorted(aux0["router_logits"].keys()), [1, 2, 3])
      y_unroll = nnx.jit(lambda b, c: b.forward_unrolled(c, **b_kw)[0].hidden_states)(b0, c0_in)
      y_blk = nnx.jit(lambda b, c: b(c, **b_kw).hidden_states)(b0, c0_in)
      np.testing.assert_allclose(np.asarray(y_unroll), np.asarray(y_blk), atol=1e-5, rtol=1e-5)
      with self.assertRaisesRegex(ValueError, "dense layer 0"):
        b0.forward_unrolled(c0_in, positions=b_kw["positions"], forced_topk_indices={0: forced_1}, layer_offset=0)

  @parameterized.named_parameters(
      ("fsdp2_tensor2", {"fsdp": 2, "tensor": 2}, 2, True),
      ("tensor2_context2", {"tensor": 2, "context": 2}, 2, False),
      ("fsdp2_expert2", {"fsdp": 2, "expert": 2}, 4, False),
  )
  def test_superblock_explicit_mesh_parity(self, exp_ici, bsz: int, use_remat: bool):
    cfg = self._sb_cfg()
    shd_cfg = dataclasses.replace(cfg, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
    h_np, cot_np, seg_np = self._sb_inputs(cfg, bsz=bsz)
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    remat_pol = m3_remat.resolve_policy(dataclasses.replace(cfg, remat_policy="full"))
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      ref2 = self._build_sb(cfg, (4, 8), one_dev)
      ref2_np = jax.tree.map(np.asarray, nnx.state(ref2))
      ((_, (y_r2, lb_r2)), (_, hx_r2)) = self._run_sb(
          cfg, ref2, jnp.asarray(h_np), jnp.asarray(seg_np), c_in=jnp.asarray(cot_np)
      )
      y_r2_np, lb_r2_np, hx_r2_np = np.asarray(y_r2), np.asarray(lb_r2), np.asarray(hx_r2)

    exp_mesh = m3_sharding.create_mesh(ici=exp_ici, devices=jax.devices()[:4], explicit=True)
    with jax.default_matmul_precision("highest"), jax.set_mesh(exp_mesh):
      ns = jax.sharding.NamedSharding(exp_mesh, jax.sharding.PartitionSpec())
      h_e, c_e, seg_e = (jax.device_put(jnp.asarray(a), ns) for a in (h_np, cot_np, seg_np))
      exp_scan = self._build_sb(shd_cfg, (4, 8), exp_mesh, state_np=ref2_np, scan=True)
      self.assertIsInstance(exp_scan.blocks, m3_scan.ScannedLayers)
      self.assertEqual(exp_scan.blocks.num_layers, 2)
      vg_cand, fwd_cand = (
          (self._build_sb(shd_cfg, (4, 8), exp_mesh, state_np=ref2_np, scan=True, remat_pol=remat_pol), exp_scan)
          if use_remat
          else (exp_scan, self._build_sb(shd_cfg, (4, 8), exp_mesh, state_np=ref2_np))
      )
      ((_, (y_e, lb_e)), (_, hx_e)) = self._run_sb(cfg, vg_cand, h_e, seg_e, c_in=c_e)
      y_f, lb_f = self._run_sb(cfg, fwd_cand, h_e, seg_e)
      for got_a, ref_a in ((y_e, y_r2_np), (lb_e, lb_r2_np), (hx_e, hx_r2_np), (y_f, y_r2_np), (lb_f, lb_r2_np)):
        np.testing.assert_allclose(np.asarray(got_a), ref_a, atol=1e-4, rtol=1e-4)

  def _build_12l_model(self, mesh, params, buffers, cfg):
    mod = m3_ergo.ErgoModel(cfg, mesh=mesh, rngs=nnx.Rngs(0))
    _assign_full_model_hf_weights(mod, params, buffers, jnp.float32)
    return mod

  def test_full_model_12l_forward_and_forced_topk_parity(self):
    comp = _load_manifest()["components"]["full_model_12l"]
    params, buffers, _, data = _load_component_bundle("full_model_12l")
    input_ids = jnp.asarray(prov.full_model_input_ids(), dtype=jnp.int32)
    h_lyrs, m_lyrs = tuple(comp["hidden_layers"]), tuple(comp["moe_layers"])
    cfg = _make_ergo_cfg(prov.MINI_HF_CONFIG, "float32")
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])

    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      m_u = self._build_12l_model(one_dev, params, buffers, cfg)
      out_u = nnx.jit(lambda m, t: m.forward_with_aux(t, capture_hidden_layers=h_lyrs, return_router_stats=True))(
          m_u, input_ids
      )
      self._assert_close(out_u.logits, data["out/logits"], _F32_TOL, "full_model_12l[unscan]/logits")
      for lyr in h_lyrs:
        self._assert_close(out_u.aux["captured_hidden"][lyr], data[f"out/layer{lyr}_hidden"], _F32_TOL, f"unscan/h{lyr}")
      for lyr in m_lyrs:
        rl = out_u.aux["router_logits"][lyr].reshape(-1, cfg.num_experts)
        self._assert_close(rl, data[f"out/layer{lyr}_router_logits"], _F32_TOL, f"unscan/rl{lyr}")
        cw, ci = _canonicalize_topk(
            np.asarray(out_u.aux["router_topk_weights"][lyr]).reshape(-1, cfg.num_experts_per_tok),
            np.asarray(out_u.aux["router_topk_indices"][lyr]).reshape(-1, cfg.num_experts_per_tok),
        )
        self._assert_close(cw, data[f"out/layer{lyr}_topk_weights"], _F32_TOL, f"unscan/tw{lyr}")
        np.testing.assert_array_equal(ci, data[f"out/layer{lyr}_topk_idx"])

      f0 = jnp.zeros((*input_ids.shape, cfg.num_experts_per_tok), dtype=jnp.int32)

      def _fwd_f(fd):
        return nnx.jit(lambda m, t: m.forward_with_aux(t, forced_topk_indices=fd, return_router_stats=True))(
            m_u, input_ids
        )

      self._assert_close(_fwd_f({}).logits, data["out/logits"], _F32_TOL, "full_model_12l[forced={}]/logits")
      np.testing.assert_array_equal(np.asarray(_fwd_f({1: f0}).aux["router_topk_indices"][1]), np.asarray(f0))
      out_all = _fwd_f({i: f0 for i in m_lyrs})
      for lyr in m_lyrs:
        np.testing.assert_array_equal(np.asarray(out_all.aux["router_topk_indices"][lyr]), np.asarray(f0))
      with self.assertRaisesRegex(ValueError, "dense layer 0"):
        m_u.forward_with_aux(input_ids, forced_topk_indices={0: f0})

  def test_full_model_12l_scan_and_unscan_grad_parity(self):
    params, buffers, _, data = _load_component_bundle("full_model_12l")
    input_ids = jnp.asarray(prov.full_model_input_ids(), dtype=jnp.int32)
    cfg = _make_ergo_cfg(prov.MINI_HF_CONFIG, "float32")
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    remat_pol = m3_remat.resolve_policy(dataclasses.replace(cfg, remat_policy="full"))

    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      m_u = self._build_12l_model(one_dev, params, buffers, cfg)
      m_s = m3_remat.apply_remat(
          m3_scan.apply_scan(self._build_12l_model(one_dev, params, buffers, cfg), param_scan_axis=cfg.param_scan_axis),
          remat_pol,
      )
      self.assertIsInstance(m_s.blocks, nnx.Sequential)
      self.assertIsInstance(m_s.blocks.layers[1], m3_scan.ScannedLayers)
      self.assertEqual((m_s.blocks.layers[0].num_layers, m_s.blocks.layers[1].num_layers), (1, 2))
      self.assertIn("scan[", str(jax.make_jaxpr(lambda m: m.forward_with_aux(input_ids))(m_s)))
      scan_logits = nnx.jit(lambda m, t: m.forward_with_aux(t))(m_s, input_ids).logits
      self._assert_close(scan_logits, data["out/logits"], _F32_TOL, "full_model_12l[scan]/logits")

      def _full_loss(m, t):
        o = m.forward_with_aux(t)
        return (
            -jnp.mean(jax.nn.log_softmax(o.logits, axis=-1)[..., 0]) + 0.01 * o.aux["moe_lb_loss"],
            o.aux["moe_lb_loss"],
        )

      vg_fn = nnx.jit(nnx.value_and_grad(_full_loss, argnums=0, has_aux=True))
      (l_un, lb_un), g_un = vg_fn(m_u, input_ids)
      (l_sc, lb_sc), g_sc = vg_fn(m_s, input_ids)
      for a, b in ((lb_sc, lb_un), (l_sc, l_un)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-4, rtol=1e-4)
      g_h = m3_scan.apply_scan(
          m3_ergo.ErgoModel(cfg, mesh=one_dev, rngs=nnx.Rngs(0)), param_scan_axis=cfg.param_scan_axis
      )
      nnx.update(g_h, g_sc)
      g_unst = nnx.state(m3_scan.unscan(g_h, m3_ergo.ErgoModel(cfg, mesh=one_dev, rngs=nnx.Rngs(0))), nnx.Param)
      jax.tree.map(
          lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-4, rtol=1e-4), g_unst, g_un
      )

      f0 = jnp.zeros((*input_ids.shape, cfg.num_experts_per_tok), dtype=jnp.int32)
      kv_tmp = m3_ergo.init_kv_cache(cfg, batch_size=input_ids.shape[0], max_seq_len=16, dtype=jnp.float32, mesh=one_dev)
      for bad_kw in (
          {"forced_topk_indices": {1: f0}},
          {"forced_topk_indices": {}},
          {"capture_hidden_layers": (0,)},
          {"return_router_stats": True},
          {"kv_cache": kv_tmp},
      ):
        with self.assertRaisesRegex(ValueError, "Unscanned"):
          m_s.forward_with_aux(input_ids, **bad_kw)

  def _fm_setup(self, *, tie: bool = False):
    cfg = dataclasses.replace(self._sb_cfg(), num_hidden_layers=8, vocab_size=256, tie_word_embeddings=tie)
    toks_4 = np.asarray(prov.full_model_input_ids(), dtype=np.int32)[:, :4] % cfg.vocab_size
    seg_4 = np.array([[1, 1, 2, 0], [1, 2, 2, 0]], dtype=np.int32)
    return cfg, toks_4, seg_4

  def test_full_model_kv_cache_and_vocab_tiling(self):
    self.assertIs(m3_ergo.ErgoForCausalLM, m3_ergo.ErgoModel)
    cfg, toks_4_np, seg_4_np = self._fm_setup()
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    toks_b1 = jnp.asarray([prov.full_model_input_ids()[0][:10]], dtype=jnp.int32) % cfg.vocab_size
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      with self.assertRaisesRegex(ValueError, "Unsupported quant_mode_str"):
        m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(0), quant_mode_str="bad_mode")
      with self.assertRaisesRegex(TypeError, "Unexpected keyword arguments"):
        m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(0), unexpected_flag=1)

      m_u = m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(0), quant_mode_str="train")
      full_logits, aux = nnx.jit(lambda m, t: m(t, return_aux=True))(m_u, toks_b1)
      self.assertTrue(bool(jnp.all(jnp.isfinite(full_logits)) and jnp.isfinite(aux["moe_lb_loss"])))
      step_fn = nnx.jit(lambda m, t, c, p: m.forward_with_aux(t, kv_cache=c, cache_position=p))
      cache = m3_ergo.init_kv_cache(cfg, batch_size=1, max_seq_len=16, dtype=jnp.float32, mesh=one_dev)
      for pos in (slice(0, 8), slice(8, 9), slice(9, 10)):
        res = step_fn(m_u, toks_b1[:, pos], cache, pos.start)
        cache = res.kv_cache
        np.testing.assert_allclose(np.asarray(res.logits), np.asarray(full_logits[:, pos]), atol=1e-5, rtol=1e-5)
      with self.assertRaisesRegex(ValueError, "Packed segment_ids is unsupported with layer_kv_cache"):
        m_u.forward_with_aux(
            toks_b1[:, :8], decoder_segment_ids=jnp.ones((1, 8), dtype=jnp.int32), kv_cache=cache, cache_position=0
        )
      t4, s4 = jnp.asarray(toks_4_np), jnp.asarray(seg_4_np)
      ref_l = nnx.jit(lambda m, t, s: m(t, decoder_segment_ids=s, return_aux=True))(m_u, t4, s4)[0]
      hidden = nnx.jit(lambda m, t, s: m.forward_with_aux(t, decoder_segment_ids=s, compute_logits=False).hidden_states)(
          m_u, t4, s4
      )
      tiled = nnx.jit(lambda m, h: m.logits_from_hidden_states_for_vocab_tiling(h))(m_u, hidden)
      np.testing.assert_allclose(np.asarray(tiled), np.asarray(ref_l), atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      ("fsdp2_tensor2", {"fsdp": 2, "tensor": 2}, False, False, False),
      ("fsdp2_context2", {"fsdp": 2, "context": 2}, False, False, False),
      ("fsdp2_ts2_untied", {"fsdp": 2, "tensor_sequence": 2}, False, False, False),
      ("fsdp2_ts2_tied", {"fsdp": 2, "tensor_sequence": 2}, True, True, False),
      ("tensor2_context2_kv", {"tensor": 2, "context": 2}, False, True, True),
  )
  def test_full_model_explicit_mesh_parity(self, exp_ici, tie: bool, run_vg: bool, check_kv: bool):
    if tie not in self._fm_ref_cache:
      cfg, toks_4_np, seg_4_np = self._fm_setup(tie=tie)
      one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
      with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
        m_ref = m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(9 if tie else 0))
        ref_state = jax.tree.map(np.asarray, nnx.state(m_ref))
        t4, s4 = jnp.asarray(toks_4_np), jnp.asarray(seg_4_np)
        ref_l_np = np.asarray(nnx.jit(lambda m, t, s: m(t, decoder_segment_ids=s, return_aux=True))(m_ref, t4, s4)[0])
        ref_unm_np = np.asarray(nnx.jit(lambda m, t: m(t, return_aux=True))(m_ref, t4)[0])
      self._fm_ref_cache[tie] = (cfg, toks_4_np, seg_4_np, ref_state, ref_l_np, ref_unm_np)
    cfg, toks_4_np, seg_4_np, ref_state, ref_l_np, ref_unm_np = self._fm_ref_cache[tie]
    shd_cfg = dataclasses.replace(cfg, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)

    def _loss(m, t, seg):
      l, a = m(t, decoder_segment_ids=seg, return_aux=True)
      return jnp.sum(l) + a["moe_lb_loss"], l

    mesh = m3_sharding.create_mesh(ici=exp_ici, devices=jax.devices()[:4], explicit=True)
    with jax.default_matmul_precision("highest"), jax.set_mesh(mesh):
      m_exp = m3_ergo.create_ergo_model(shd_cfg, mesh=mesh, rngs=nnx.Rngs(0))
      nnx.update(
          m_exp, jax.tree.map(lambda r, p: jax.device_put(jnp.asarray(r), p.sharding), ref_state, nnx.state(m_exp))
      )
      if not check_kv:
        m_exp = m3_scan.apply_scan(m_exp, param_scan_axis=shd_cfg.param_scan_axis)
      ns = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      t_e, s_e = jax.device_put(jnp.asarray(toks_4_np), ns), jax.device_put(jnp.asarray(seg_4_np), ns)
      fn = nnx.value_and_grad(_loss, argnums=0, has_aux=True) if run_vg else _loss
      out = nnx.jit(fn)(m_exp, t_e, s_e)
      _, exp_l = out[0] if run_vg else out
      np.testing.assert_allclose(np.asarray(exp_l), ref_l_np, atol=1e-4, rtol=1e-4)
      if check_kv:
        step_fn = nnx.jit(lambda m, t, c, p: m.forward_with_aux(t, kv_cache=c, cache_position=p))
        kv_e = m3_ergo.init_kv_cache(shd_cfg, batch_size=2, max_seq_len=8, dtype=jnp.float32, mesh=mesh)
        p_e = step_fn(m_exp, t_e[:, :3], kv_e, 0)
        d_e = step_fn(m_exp, t_e[:, 3:4], p_e.kv_cache, 3)
        np.testing.assert_allclose(np.asarray(p_e.logits), ref_unm_np[:, :3], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(d_e.logits), ref_unm_np[:, 3:4], atol=1e-4, rtol=1e-4)

  def test_utils_ergo_tflops_and_jitted_engine_loss(self):
    """Verifies Ergo TFLOPs math, jitted engine loss fallback, and `configure_ergo_engine`."""
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR  # pylint: disable=import-outside-toplevel

    base_yml = str(pathlib.Path(MAXTEXT_CONFIGS_DIR) / "base.yml")
    with tempfile.TemporaryDirectory() as tmpd:
      common_args = [
          "",
          base_yml,
          "use_m3_model=true",
          "skip_jax_distributed_system=true",
          f"base_output_directory={tmpd}",
          "per_device_batch_size=2",
          "max_target_length=16",
          "base_emb_dim=64",
          "base_num_decoder_layers=4",
          "base_num_query_heads=4",
          "base_num_kv_heads=2",
          "head_dim=16",
          "vocab_size=256",
          "base_mlp_dim=128",
          "first_num_dense_layers=1",
          "base_moe_mlp_dim=32",
          "shared_experts=2",
          "num_experts=8",
          "num_experts_per_tok=2",
          "sliding_window_size=4",
          "inhomogeneous_layer_cycle_interval=4",
          "gradient_accumulation_steps=1",
      ]
      py_tfl = pyconfig.initialize(common_args)
      py_full_w = pyconfig.initialize([*common_args, "sliding_window_size=16"])
      py_accum2 = pyconfig.initialize([*common_args, "gradient_accumulation_steps=2"])
      py_dpo = pyconfig.initialize([*common_args, "use_dpo=true", "packing=false", "dataset_type=synthetic"])
      py_11t = pyconfig.initialize(
          [
              "",
              base_yml,
              "use_m3_model=true",
              "skip_jax_distributed_system=true",
              f"base_output_directory={tmpd}",
              "per_device_batch_size=1",
              "max_target_length=128",
              "base_emb_dim=8192",
              "base_num_decoder_layers=64",
              "base_num_query_heads=64",
              "base_num_kv_heads=8",
              "head_dim=128",
              "vocab_size=262144",
              "base_mlp_dim=32768",
              "first_num_dense_layers=1",
              "base_moe_mlp_dim=4096",
              "shared_experts=2",
              "num_experts=256",
              "num_experts_per_tok=8",
              "sliding_window_size=512",
              "inhomogeneous_layer_cycle_interval=4",
          ]
      )

    # Analytical TFLOPs check: 1 dense + 3 MoE layers, cycle=4 (1 global + 3 sliding), B=2, S=16.
    tot, w_tf, a_tf = m3_ergo.calculate_ergo_tflops_per_device(py_tfl, log=False)
    b, s, e, hq, hkv, d, v = 2, 16, 64, 4, 2, 16, 256
    exp_attn_w = 4 * 4 * b * s * e * (hq + hkv) * d
    exp_dense = 4 * b * s * e * 128
    exp_moe = 3 * 2 * b * s * e * (2 * 32 * 2 + 2 * 64 + 8)
    exp_unemb = 2 * b * s * e * v
    exp_w_tf = (exp_attn_w + exp_dense + exp_moe + exp_unemb) * 3 / 1e12
    exp_a_tf = (2 * b * (s**2) * hq * d + 3 * 4 * b * (s * 4 - 0.5 * 16) * hq * d) * 3 / 1e12
    self.assertAlmostEqual(w_tf, exp_w_tf, places=14)
    self.assertAlmostEqual(a_tf, exp_a_tf, places=14)
    self.assertAlmostEqual(tot, exp_w_tf + exp_a_tf, places=14)

    # Full-window, grad-accum / DPO scaling, and 1.1T MaxTextConfig TFLOPs properties.
    full_w = m3_ergo.calculate_ergo_tflops_per_device(py_full_w, log=False)
    self.assertAlmostEqual(full_w[1], w_tf, places=14)
    self.assertGreater(full_w[2], a_tf)
    accum2 = m3_ergo.calculate_ergo_tflops_per_device(py_accum2, log=False)
    self.assertAlmostEqual(accum2[0], 2.0 * tot, places=14)
    dpo_tot, _, dpo_a = m3_ergo.calculate_ergo_tflops_per_device(py_dpo, log=False)
    self.assertAlmostEqual(dpo_tot, tot + (w_tf + a_tf) / 3.0, places=14)
    self.assertAlmostEqual(dpo_a, a_tf * (4.0 / 3.0), places=14)
    base_tot, base_w, base_a = m3_ergo.calculate_ergo_tflops_per_device(py_11t, log=False)
    self.assertGreater(base_tot, 0.0)
    self.assertGreater(base_w, base_a)

    # Jitted engine loss (direct `jax.jit` exercising `_FallbackWeightedMetric` pytree + scanned/unscanned + mask + grad).
    cfg = dataclasses.replace(
        _make_ergo_cfg(prov.COMPONENT_HF_CONFIG, "float32"),
        num_hidden_layers=4,
        num_dense_blocks=1,
        global_attention_every_n_layers=4,
        sliding_window=4,
        router_aux_loss_coef=0.0,
    )
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    toks = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=jnp.int32)
    targets = jnp.asarray([[2, 3, 4, 0], [6, 7, 0, 0]], dtype=jnp.int32)
    t_mask = jnp.asarray([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=jnp.int32)
    jitted_loss = jax.jit(m3_ergo.ergo_engine_loss_fn, static_argnames=("config", "is_train"))
    self.assertEqual(py_tfl.load_balance_loss_weight, 0.0)
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(one_dev):
      m_unscanned = m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(11))
      m_scanned = m3_scan.apply_scan(
          m3_ergo.create_ergo_model(cfg, mesh=one_dev, rngs=nnx.Rngs(11)),
          param_scan_axis=cfg.param_scan_axis,
      )
      m_coef = m3_ergo.create_ergo_model(
          dataclasses.replace(cfg, router_aux_loss_coef=0.05), mesh=one_dev, rngs=nnx.Rngs(11)
      )
      batch_masked = {"inputs": toks, "targets": targets, "targets_segmentation": t_mask}
      batch_full = {"inputs": toks, "targets": targets}
      wm_u, aux_u = jitted_loss(m_unscanned, None, batch_masked, is_train=True)
      wm_s, aux_s = jitted_loss(m_scanned, None, batch_masked, is_train=True)
      wm_f, aux_f = jitted_loss(m_unscanned, None, batch_full, is_train=True)
      # base.yml default load_balance_loss_weight=0.0 must not clobber model.config.router_aux_loss_coef=0.05.
      wm_c, aux_c = jitted_loss(m_coef, py_tfl, batch_masked, is_train=True)

      # Reference cross-entropy verification on masked tokens.
      ref_out = m_unscanned.forward_with_aux(toks)
      ref_lse = jax.nn.log_softmax(ref_out.logits.astype(jnp.float32), axis=-1)
      ref_nll = -jnp.take_along_axis(ref_lse, targets[..., None], axis=-1).squeeze(-1)
      ref_w = jnp.asarray(t_mask, jnp.float32)
      ref_xent = jnp.sum(ref_nll * ref_w)
      ref_ce = ref_xent / jnp.sum(ref_w)

      np.testing.assert_allclose(float(aux_u["total_weights"]), 5.0, atol=1e-6)
      np.testing.assert_allclose(float(aux_f["total_weights"]), 8.0, atol=1e-6)
      np.testing.assert_allclose(float(aux_u["xent_sum"]), float(ref_xent), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(float(aux_u["ce_loss"]), float(ref_ce), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(float(wm_u.unreduced_sum / wm_u.denominator), float(ref_ce), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(float(wm_s.unreduced_sum), float(wm_u.unreduced_sum), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(float(aux_s["moe_lb_loss"]), float(aux_u["moe_lb_loss"]), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(
          float(wm_f.unreduced_sum / wm_f.denominator), float(aux_f["ce_loss"]), atol=1e-5, rtol=1e-5
      )
      self.assertGreater(float(aux_u["moe_lb_loss"]), 0.0)
      expected_c = float(aux_c["ce_loss"]) + 0.05 * float(aux_c["moe_lb_loss"])
      np.testing.assert_allclose(float(wm_c.unreduced_sum / wm_c.denominator), expected_c, atol=1e-5, rtol=1e-5)
      self.assertGreater(abs(float(wm_c.unreduced_sum / wm_c.denominator) - float(ref_ce)), 1e-4)

      # Jitted parameter gradients are finite and non-zero on lm_head.
      def _scalar(m):
        wm_g, _ = m3_ergo.ergo_engine_loss_fn(m, None, batch_masked, is_train=True)
        return wm_g.unreduced_sum / wm_g.denominator

      _, grads = nnx.jit(nnx.value_and_grad(_scalar))(m_unscanned)
      grad_leaves = jax.tree.leaves(grads)
      self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in grad_leaves))
      self.assertGreater(float(jnp.linalg.norm(grads.lm_head.kernel[...])), 0.0)
      coef_state = jax.tree.map(np.asarray, nnx.state(m_coef))

    # Explicit (fsdp=2, tensor=2) parity on vocab-sharded logits (`_cross_entropy_losses` `auto_axes` branch).
    exp_mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4], explicit=True)
    shd_cfg = dataclasses.replace(m_coef.config, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
    with jax.default_matmul_precision("highest"), jax.sharding.set_mesh(exp_mesh):
      m_exp = m3_ergo.create_ergo_model(shd_cfg, mesh=exp_mesh, rngs=nnx.Rngs(0))
      nnx.update(
          m_exp, jax.tree.map(lambda r, p: jax.device_put(jnp.asarray(r), p.sharding), coef_state, nnx.state(m_exp))
      )
      b_shd = jax.sharding.NamedSharding(exp_mesh, jax.sharding.PartitionSpec("fsdp", None))
      b_exp = {k: jax.device_put(v, b_shd) for k, v in batch_masked.items()}
      wm_e, aux_e = jitted_loss(m_exp, py_tfl, b_exp, is_train=True)
      np.testing.assert_allclose(float(wm_e.unreduced_sum / wm_e.denominator), expected_c, atol=1e-4, rtol=1e-4)
      for key in ("ce_loss", "moe_lb_loss", "xent_sum", "total_weights"):
        np.testing.assert_allclose(float(aux_e[key]), float(aux_c[key]), atol=1e-4, rtol=1e-4)

    # Non-bool is_train fails fast, and configure_ergo_engine registers the loss + clears gen_model_input_fn.
    with self.assertRaisesRegex(TypeError, "is_train must be bool"):
      m3_ergo.ergo_engine_loss_fn(m_unscanned, None, batch_masked, is_train=1)  # type: ignore[arg-type]

    class _StubEngine:
      """Minimal engine double recording loss and input-hook registrations."""

      def __init__(self):
        self.calls = []

      def with_loss_fn(self, fn, has_aux=False):
        self.calls.append(("loss", fn, has_aux))
        return self

      def with_gen_model_input_fn(self, fn):
        self.calls.append(("gen", fn))
        return self

    stub = _StubEngine()
    ret = m3_ergo.configure_ergo_engine(stub)
    self.assertIs(ret, stub)
    self.assertEqual(stub.calls, [("loss", m3_ergo.ergo_engine_loss_fn, True), ("gen", None)])

  def test_ergo_pyconfig_and_registries(self):
    """Verifies `ergo-1.1t`/`ergo-mini` registries and `base.yml` -> `ErgoConfig()` parity."""
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from maxtext.m3 import models as m3_models  # pylint: disable=import-outside-toplevel
    from maxtext.m3.configs.pyconfig_bridge import from_pyconfig  # pylint: disable=import-outside-toplevel
    from maxtext.m3.models.registry import MODEL_GARDEN_REGISTRY  # pylint: disable=import-outside-toplevel

    for name in ("ergo-1.1t", "ergo-mini"):
      self.assertIn(name, MODEL_GARDEN_REGISTRY)
      self.assertIn(name, m3_models.MODEL_REGISTRY)
      self.assertIn(name, m3_models.MODEL_SUPPORTED_MESH_AXES)
      self.assertIn(name, m3_models.MODEL_EXPLICIT_SHARDING_SUPPORT)
      self.assertIn(name, m3_models.MODEL_MOE_EXECUTOR_SUPPORT)
      self.assertIn(name, m3_models.MODEL_FLOPS_REGISTRY)
      self.assertIn(name, m3_models.MODEL_ENGINE_CONFIG_REGISTRY)

    base_yml = str(_REPO_ROOT / "src" / "maxtext" / "configs" / "base.yml")
    py_11t = pyconfig.initialize(["", base_yml, "model_name=ergo-1.1t", "skip_jax_distributed_system=true"])
    self.assertTrue(py_11t.use_m3_model)
    self.assertEqual(
        m3_ergo.ErgoConfig.from_maxtext_config(py_11t),
        dataclasses.replace(m3_ergo.ErgoConfig(), remat_policy="full", max_target_length=2048),
    )

    py_mini = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=ergo-mini",
            "skip_jax_distributed_system=true",
            "override_model_config=true",
            "dtype=float32",
            "weight_dtype=float32",
        ]
    )
    bridge_cfg, _ = from_pyconfig(py_mini)
    self.assertIsInstance(bridge_cfg, m3_ergo.ErgoModelConfig)
    self.assertEqual((bridge_cfg.compute_dtype.value, bridge_cfg.param_dtype.value), ("float32", "float32"))
    one_dev = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.sharding.set_mesh(one_dev):
      tiny_cfg = m3_ergo.ErgoModelConfig.from_model_name(
          "ergo-mini",
          hidden_size=64,
          num_hidden_layers=4,
          num_attention_heads=4,
          num_key_value_heads=2,
          head_dim=16,
          first_dense_intermediate_size=128,
          moe_intermediate_size=32,
          shared_intermediate_size=64,
          vocab_size=128,
      )
      tiny_model = m3_models.create_model(tiny_cfg, one_dev, rngs=nnx.Rngs(0))
      toks = jnp.ones((1, 4), dtype=jnp.int32)
      self.assertEqual(nnx.jit(lambda m, t: m(t))(tiny_model, toks).shape, (1, 4, 128))


if __name__ == "__main__":
  absltest.main()
