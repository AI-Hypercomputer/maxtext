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
import os
import pathlib
import sys
from typing import Any

_REPO_ROOT = pathlib.Path(os.path.abspath(__file__)).parents[3]
if __name__ == "__main__" and str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
  sys.path.insert(0, str(_SRC_ROOT))

from absl.testing import absltest  # pylint: disable=wrong-import-position
from flax import nnx  # pylint: disable=wrong-import-position
import jax  # pylint: disable=wrong-import-position
import jax.numpy as jnp  # pylint: disable=wrong-import-position
import ml_dtypes  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position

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
  )


@dataclasses.dataclass(frozen=True)
class _M3DisabledConfig:
  use_m3_model: bool = False


class ErgoParityTest(absltest.TestCase):
  """Verifies Ergo m3 config invariants, primitives, attention, and parity."""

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


if __name__ == "__main__":
  absltest.main()
