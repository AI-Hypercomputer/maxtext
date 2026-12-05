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
"""CPU unit & cross-repo E2E parity tests for MaxText M1 + M3 weight conversion."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
from maxtext.integration.vllm.maxtext_manifest_generator import (
    generate_maxtext_to_hf_manifest,
    generate_maxtext_to_hf_manifest_dict,
)
from maxtext.integration.vllm.weight_converter import (
    WeightConverter,
    _pick_trainer_mesh_spec,
    is_weight_mapping_manifest,
    validate_weight_sync_against_manifest,
)
from maxtext.integration.vllm.weight_mapping import (
    SCHEMA_VERSION,
    execute_manifest,
    from_hf,
    from_hf_impl,
    invert_manifest,
    to_hf,
    to_hf_impl,
    validate_manifest,
)
import numpy as np
import pytest


def _m(rules: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
  return {
      "schema_version": SCHEMA_VERSION,
      "expert_axis_grouped": False,
      "stripes": {},
      "tied_keys": [],
      "dropped_keys": [],
      "rules": rules,
      **kw,
  }


def _round_trip_jax(manifest: dict[str, Any], src: dict[str, jax.Array]) -> dict[str, jax.Array]:
  """Verify JIT round-trip parity and zero-FLOP ``jax.eval_shape`` compatibility."""
  validate_manifest(manifest)
  dst = jax.jit(lambda w: to_hf_impl(manifest, w))(src)
  inv = invert_manifest(manifest)
  validate_manifest(inv)
  rec = jax.jit(lambda w: from_hf_impl(inv, w))(dst)
  assert set(rec) == set(src)
  for k, v in src.items():
    assert rec[k].shape == v.shape and rec[k].dtype == v.dtype
    np.testing.assert_array_equal(np.asarray(rec[k]), np.asarray(v))
  # Verify jax.eval_shape works with zero FLOPs
  abs_src = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in src.items()}
  abs_dst = jax.eval_shape(lambda w: to_hf_impl(manifest, w), abs_src)
  for k, v in dst.items():
    assert abs_dst[k].shape == v.shape and abs_dst[k].dtype == v.dtype
  return dst


# ---------------------------------------------------------------------------
# M1: Pure-JAX 12-op executor, inverter, and validator
# ---------------------------------------------------------------------------


def test_m1_all_12_ops_jit_and_eval_shape_round_trip() -> None:
  rng = np.random.default_rng(0)

  def bf16(*s: int) -> jax.Array:
    return jnp.asarray(rng.standard_normal(s), dtype=jnp.bfloat16)

  # stack / unstack
  es = [bf16(4, 6) for _ in range(3)]
  _round_trip_jax(
      _m([{"source_keys": ["e0", "e1", "e2"], "target_keys": ["s"], "ops": [{"stack": {"axis": 0}}]}]),
      {"e0": es[0], "e1": es[1], "e2": es[2]},
  )
  # concat / split
  _round_trip_jax(
      _m([{"source_keys": ["a", "b"], "target_keys": ["c"], "ops": [{"concat": {"axis": 0, "sizes": [4, 6]}}]}]),
      {"a": bf16(4, 8), "b": bf16(6, 8)},
  )
  # reshape + transpose
  _round_trip_jax(
      _m(
          [
              {
                  "source_keys": ["x"],
                  "target_keys": ["y"],
                  "ops": [
                      {"reshape": {"src_shape": [2, 3, 4], "dst_shape": [6, 4]}},
                      {"transpose": {"axes": [1, 0]}},
                  ],
              }
          ]
      ),
      {"x": bf16(2, 3, 4)},
  )
  # pad / slice (and unpad alias)
  p = bf16(5, 4)
  dst_p = _round_trip_jax(
      _m([{"source_keys": ["p"], "target_keys": ["q"], "ops": [{"pad": {"axis": 0, "sizes": [1, 2]}}]}]),
      {"p": p},
  )
  unpadded = execute_manifest(
      _m([{"source_keys": ["q"], "target_keys": ["p"], "ops": [{"unpad": {"axis": 0, "sizes": [1, 2]}}]}]),
      dst_p,
  )
  np.testing.assert_array_equal(np.asarray(unpadded["p"]), np.asarray(p))

  # repeat / unrepeat (first-copy strided slice, preserves dtype without averaging)
  r = bf16(2, 4)
  dst_r = _round_trip_jax(
      _m([{"source_keys": ["r"], "target_keys": ["rr"], "ops": [{"repeat": {"axis": 0, "times": 3}}]}]),
      {"r": r},
  )
  non_uniform = jnp.asarray([[1.0, 2.0], [99.0, 99.0]], dtype=jnp.bfloat16)
  unrep = execute_manifest(
      _m([{"source_keys": ["rr"], "target_keys": ["r"], "ops": [{"unrepeat": {"axis": 0, "times": 2}}]}]),
      {"rr": non_uniform},
  )
  assert unrep["r"].dtype == jnp.bfloat16
  np.testing.assert_array_equal(np.asarray(unrep["r"]), np.asarray(non_uniform[:1]))
  del dst_r

  # Transitive dropped_keys inversion + static chain & legacy-op rejection
  m_drop = _m(
      [
          {"source_keys": ["keep"], "target_keys": ["keep"], "ops": []},
          {"source_keys": ["drop_src"], "target_keys": ["__tmp__:d"], "ops": []},
          {"source_keys": ["__tmp__:d"], "target_keys": ["drop_dst"], "ops": []},
      ]
  )
  m_drop["dropped_keys"] = ["drop_src"]
  out_drop = execute_manifest(m_drop, {"keep": r})
  inv_drop = invert_manifest(m_drop)
  assert inv_drop["dropped_keys"] == ["drop_dst"]
  rec_drop = execute_manifest(inv_drop, out_drop)
  assert set(rec_drop) == {"keep"}
  for bad_op in ({"slice": {"axis": 0, "sizes": [0, 1]}}, {"mean_pool": {"axis": 0, "times": 2}}):
    with pytest.raises(ValueError, match="unknown op"):
      validate_manifest(_m([{"source_keys": ["a"], "target_keys": ["b"], "ops": [bad_op]}]))
  with pytest.raises(ValueError, match="Unconsumed temporary"):
    validate_manifest(_m([{"source_keys": ["a"], "target_keys": ["__tmp__:x"], "ops": []}]))

  # scale + cast
  s32 = jnp.asarray(rng.standard_normal((4, 4)), dtype=jnp.float32)
  _round_trip_jax(
      _m([{"source_keys": ["s"], "target_keys": ["t"], "ops": [{"scale": {"factor": 4.0}}]}]),
      {"s": s32},
  )
  _round_trip_jax(
      _m(
          [
              {
                  "source_keys": ["c"],
                  "target_keys": ["d"],
                  "ops": [{"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}],
              }
          ]
      ),
      {"c": bf16(4, 4)},
  )

  # JSON str wrappers enforce str
  with pytest.raises(TypeError, match="to_hf expects src_rule to be str"):
    to_hf(_m([]), {})  # type: ignore[arg-type]
  with pytest.raises(TypeError, match="from_hf expects dst_rule to be str"):
    from_hf(_m([]), {})  # type: ignore[arg-type]


def test_m1_protocol_conformance_invariants() -> None:
  """Verify pass-through, default_float_dtype, batched concat/split, and __tmp__:* rules."""
  # 1. Batched concat (4 -> 2) and split (2 -> 4)
  a0, a1 = jnp.ones((2, 3), dtype=jnp.bfloat16), jnp.full((4, 3), 2.0, dtype=jnp.bfloat16)
  b0, b1 = jnp.full((2, 3), 3.0, dtype=jnp.bfloat16), jnp.full((4, 3), 4.0, dtype=jnp.bfloat16)
  m_batched = _m(
      [
          {
              "source_keys": ["a0", "a1", "b0", "b1"],
              "target_keys": ["ab0", "ab1"],
              "ops": [{"concat": {"axis": 0, "sizes": [2, 4]}}],
          }
      ]
  )
  dst_b = _round_trip_jax(m_batched, {"a0": a0, "a1": a1, "b0": b0, "b1": b1})
  np.testing.assert_array_equal(np.asarray(dst_b["ab0"]), np.asarray(jnp.concatenate([a0, a1], axis=0)))
  np.testing.assert_array_equal(np.asarray(dst_b["ab1"]), np.asarray(jnp.concatenate([b0, b1], axis=0)))

  # 2. Unlisted pass-through + default_float_dtype (never casts __tmp__:* intermediates or ints)
  x_f32 = jnp.ones((4,), dtype=jnp.float32)
  extra_i = jnp.arange(4, dtype=jnp.int32)
  m_dfd = _m(
      [
          {"source_keys": ["x"], "target_keys": ["__tmp__:x"], "ops": []},
          {
              "source_keys": ["__tmp__:x"],
              "target_keys": ["x_fp32"],
              "ops": [{"cast": {"src_dtype": "float32", "dst_dtype": "float32"}}],
          },
          {"source_keys": ["y"], "target_keys": ["y_bf16"], "ops": []},
      ],
      default_float_dtype="bfloat16",
  )
  out_dfd = execute_manifest(m_dfd, {"x": x_f32, "y": x_f32, "pass_f": x_f32, "pass_i": extra_i})
  assert out_dfd["x_fp32"].dtype == jnp.float32
  assert out_dfd["y_bf16"].dtype == jnp.bfloat16
  assert out_dfd["pass_f"].dtype == jnp.bfloat16
  assert out_dfd["pass_i"].dtype == jnp.int32

  # 3. tied_keys round-trip under pass-through + target-matched dropped_keys
  m_tied = _m(
      [
          {"source_keys": ["embed"], "target_keys": ["embed"], "ops": []},
          {"source_keys": ["s"], "target_keys": ["__tmp__:mid"], "ops": []},
          {"source_keys": ["__tmp__:mid"], "target_keys": ["drop_t"], "ops": []},
      ],
      tied_keys=[["embed", "lm_head"]],
      dropped_keys=["drop_t"],
  )
  out_t = execute_manifest(m_tied, {"embed": a0, "s": a0})
  assert set(out_t) == {"embed", "lm_head"}
  inv_t = invert_manifest(m_tied)
  assert inv_t["dropped_keys"] == ["drop_t", "lm_head"]
  assert set(execute_manifest(inv_t, out_t)) == {"embed"}

  # 4. Strict __tmp__:* validator & runtime rejections
  for bad in (
      _m([{"source_keys": [""], "target_keys": ["b"], "ops": []}]),
      _m([{"source_keys": ["__tmp__:"], "target_keys": ["b"], "ops": []}]),
      _m([], tied_keys=[["__tmp__:a", "b"]]),
      _m([], dropped_keys=["__tmp__:a"]),
      _m(
          [
              {"source_keys": ["a"], "target_keys": ["__tmp__:t"], "ops": []},
              {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
              {"source_keys": ["__tmp__:t"], "target_keys": ["c"], "ops": []},
          ]
      ),
      _m(
          [
              {
                  "source_keys": ["a"],
                  "target_keys": ["real", "__tmp__:t"],
                  "ops": [{"split": {"axis": 0, "sizes": [1, 1]}}],
              },
              {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
          ]
      ),
      _m(
          [
              {"source_keys": ["a"], "target_keys": ["__tmp__:t"], "ops": [], "sharding": ["tp"]},
              {"source_keys": ["__tmp__:t"], "target_keys": ["b"], "ops": []},
          ]
      ),
      _m([], default_float_dtype="int32"),
  ):
    with pytest.raises(ValueError):
      validate_manifest(bad)

  with pytest.raises(ValueError, match="__tmp__:"):
    execute_manifest(_m([]), {"__tmp__:bad": a0})

  with pytest.raises(ValueError, match="duplicate target key"):
    invert_manifest(
        _m(
            [
                {"source_keys": ["x"], "target_keys": ["a"], "ops": []},
                {"source_keys": ["x"], "target_keys": ["b"], "ops": []},
            ]
        )
    )


# ---------------------------------------------------------------------------
# M3: MaxText -> HF manifest generator (Qwen2.5 dense + Qwen3.5-MoE)
# ---------------------------------------------------------------------------


def _scan_arr(arr: jax.Array, param_scan_axis: int, depth: int = 1) -> jax.Array:
  """Mimic ``nnx_scan.create_scanned_layers`` axis placement on leading scan dims."""
  if depth == 1:
    return jnp.moveaxis(arr, 0, param_scan_axis) if param_scan_axis != 0 and arr.ndim > param_scan_axis else arr
  # depth == 2: outer dim 0 (B), inner dim 1 (C-1)
  inner_moved = (
      jnp.moveaxis(arr, 1, param_scan_axis + 1) if param_scan_axis != 0 and (arr.ndim - 1) > param_scan_axis else arr
  )
  return (
      jnp.moveaxis(inner_moved, 0, param_scan_axis)
      if param_scan_axis != 0 and inner_moved.ndim > param_scan_axis
      else inner_moved
  )


def _build_maxtext_qwen2_state(
    *,
    vocab_size: int = 64,
    padded_vocab_size: int = 64,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    num_layers: int = 1,
    scan_layers: bool = False,
    param_scan_axis: int = 1,
    tie_word_embeddings: bool = True,
    seed: int = 42,
) -> tuple[Any, dict[str, jax.Array]]:
  """Build a synthetic Qwen2.5 MaxText config and state dict."""
  rng = np.random.default_rng(seed)

  def r(*s: int) -> jax.Array:
    return jnp.asarray(rng.standard_normal(s), dtype=jnp.bfloat16)

  hd = hidden_size // num_heads
  cfg = SimpleNamespace(
      decoder_block="qwen2",
      num_decoder_layers=num_layers,
      param_scan_axis=param_scan_axis,
      scan_layers=scan_layers,
      quantization="",
  )
  state: dict[str, jax.Array] = {
      "params.token_embedder.embedding": r(padded_vocab_size, hidden_size),
      "params.decoder.decoder_norm.scale": r(hidden_size),
  }
  if not tie_word_embeddings:
    state["params.decoder.logits_dense.kernel"] = r(hidden_size, padded_vocab_size)
  if scan_layers:
    p = "params.decoder.layers"
    raw = {
        f"{p}.pre_self_attention_layer_norm.scale": r(num_layers, hidden_size),
        f"{p}.self_attention.query.kernel": r(num_layers, hidden_size, num_heads, hd),
        f"{p}.self_attention.query.bias": r(num_layers, num_heads, hd),
        f"{p}.self_attention.key.kernel": r(num_layers, hidden_size, num_kv_heads, hd),
        f"{p}.self_attention.key.bias": r(num_layers, num_kv_heads, hd),
        f"{p}.self_attention.value.kernel": r(num_layers, hidden_size, num_kv_heads, hd),
        f"{p}.self_attention.value.bias": r(num_layers, num_kv_heads, hd),
        f"{p}.self_attention.out.kernel": r(num_layers, num_heads, hd, hidden_size),
        f"{p}.post_self_attention_layer_norm.scale": r(num_layers, hidden_size),
        f"{p}.mlp.wi_0.kernel": r(num_layers, hidden_size, intermediate_size),
        f"{p}.mlp.wi_1.kernel": r(num_layers, hidden_size, intermediate_size),
        f"{p}.mlp.wo.kernel": r(num_layers, intermediate_size, hidden_size),
    }
    state.update({k: _scan_arr(v, param_scan_axis, depth=1) for k, v in raw.items()})
  else:
    for i in range(num_layers):
      p = f"params.decoder.layers_{i}"
      state.update(
          {
              f"{p}.pre_self_attention_layer_norm.scale": r(hidden_size),
              f"{p}.self_attention.query.kernel": r(hidden_size, num_heads, hd),
              f"{p}.self_attention.query.bias": r(num_heads, hd),
              f"{p}.self_attention.key.kernel": r(hidden_size, num_kv_heads, hd),
              f"{p}.self_attention.key.bias": r(num_kv_heads, hd),
              f"{p}.self_attention.value.kernel": r(hidden_size, num_kv_heads, hd),
              f"{p}.self_attention.value.bias": r(num_kv_heads, hd),
              f"{p}.self_attention.out.kernel": r(num_heads, hd, hidden_size),
              f"{p}.post_self_attention_layer_norm.scale": r(hidden_size),
              f"{p}.mlp.wi_0.kernel": r(hidden_size, intermediate_size),
              f"{p}.mlp.wi_1.kernel": r(hidden_size, intermediate_size),
              f"{p}.mlp.wo.kernel": r(intermediate_size, hidden_size),
          }
      )
  return cfg, state


def _build_maxtext_qwen35_moe_state(
    *,
    vocab_size: int = 64,
    hidden_size: int = 64,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    d_k: int = 8,
    d_v: int = 8,
    num_experts: int = 4,
    moe_intermediate_size: int = 192,
    shared_intermediate_size: int = 64,
    scan_layers: bool = False,
    param_scan_axis: int = 1,
    decoder_block: str = "qwen3_5",
    seed: int = 123,
) -> tuple[Any, dict[str, jax.Array]]:
  """Build a synthetic Qwen3.5 / Qwen3-Next MoE MaxText config and state dict."""
  rng = np.random.default_rng(seed)

  def r(*s: int, dt: Any = jnp.bfloat16) -> jax.Array:
    return jnp.asarray(rng.standard_normal(s), dtype=dt)

  v_per_k = num_v_heads // num_k_heads
  qkvz_dim = num_k_heads * (2 * d_k + 2 * v_per_k * d_v)
  ba_dim = num_k_heads * 2 * v_per_k
  conv_dim = 2 * num_k_heads * d_k + num_v_heads * d_v
  cfg = SimpleNamespace(
      decoder_block=decoder_block,
      num_decoder_layers=2,
      inhomogeneous_layer_cycle_interval=2,
      param_scan_axis=param_scan_axis,
      scan_layers=scan_layers,
      quantization="",
      gdn_conv_num_key_heads=num_k_heads,
      gdn_conv_num_value_heads=num_v_heads,
      gdn_key_head_dim=d_k,
      gdn_value_head_dim=d_v,
  )
  state: dict[str, jax.Array] = {
      "params.token_embedder.embedding": r(vocab_size, hidden_size),
      "params.decoder.decoder_norm.scale": r(hidden_size),
      "params.decoder.logits_dense.kernel": r(hidden_size, vocab_size),
  }

  def _add_layer(prefix: str, is_global: bool, extra_dims: tuple[int, ...]) -> None:
    ed = extra_dims
    depth = len(ed)
    raw: dict[str, jax.Array] = {
        f"{prefix}.input_layernorm.scale": r(*ed, hidden_size),
        f"{prefix}.post_attention_layernorm.scale": r(*ed, hidden_size),
        f"{prefix}.mlp.routed_experts.gate.kernel": r(*ed, hidden_size, num_experts),
        f"{prefix}.mlp.routed_experts.wi_0": r(*ed, num_experts, hidden_size, moe_intermediate_size),
        f"{prefix}.mlp.routed_experts.wi_1": r(*ed, num_experts, hidden_size, moe_intermediate_size),
        f"{prefix}.mlp.routed_experts.wo": r(*ed, num_experts, moe_intermediate_size, hidden_size),
        f"{prefix}.mlp.shared_expert_gate.kernel": r(*ed, hidden_size, 1),
        f"{prefix}.mlp.shared_expert.wi_0.kernel": r(*ed, hidden_size, shared_intermediate_size),
        f"{prefix}.mlp.shared_expert.wi_1.kernel": r(*ed, hidden_size, shared_intermediate_size),
        f"{prefix}.mlp.shared_expert.wo.kernel": r(*ed, shared_intermediate_size, hidden_size),
    }
    if is_global:
      raw.update(
          {
              # Real MaxText Qwen3 hybrid query.kernel shape is (D, H, 2*D_h).
              f"{prefix}.attention.attention.query.kernel": r(*ed, hidden_size, num_heads, 2 * head_dim),
              f"{prefix}.attention.attention.key.kernel": r(*ed, hidden_size, num_kv_heads, head_dim),
              f"{prefix}.attention.attention.value.kernel": r(*ed, hidden_size, num_kv_heads, head_dim),
              f"{prefix}.attention.attention.out.kernel": r(*ed, num_heads, head_dim, hidden_size),
              f"{prefix}.attention.attention.query_norm.scale": r(*ed, head_dim),
              f"{prefix}.attention.attention.key_norm.scale": r(*ed, head_dim),
          }
      )
    else:
      raw.update(
          {
              f"{prefix}.attention.conv1d.kernel": r(*ed, 4, 1, conv_dim),
              f"{prefix}.attention.in_proj_qkvz.kernel": r(*ed, hidden_size, qkvz_dim),
              f"{prefix}.attention.in_proj_ba.kernel": r(*ed, hidden_size, ba_dim),
              f"{prefix}.attention.A_log": r(*ed, num_v_heads, dt=jnp.float32),
              f"{prefix}.attention.dt_bias": r(*ed, num_v_heads),
              f"{prefix}.attention.norm.rms_norm.scale": r(*ed, d_v),
              f"{prefix}.attention.out_proj.kernel": r(*ed, num_v_heads * d_v, hidden_size),
          }
      )
    if depth > 0:
      state.update({k: _scan_arr(v, param_scan_axis, depth=depth) for k, v in raw.items()})
    else:
      state.update(raw)

  if scan_layers:
    _add_layer("params.decoder.layers.local_layers", is_global=False, extra_dims=(1, 1))
    _add_layer("params.decoder.layers.global_layer", is_global=True, extra_dims=(1,))
  else:
    _add_layer("params.decoder.layers_0", is_global=False, extra_dims=())
    _add_layer("params.decoder.layers_1", is_global=True, extra_dims=())
  return cfg, state


@pytest.mark.parametrize("scan_layers,param_scan_axis", [(False, 1), (True, 1), (True, 0), (True, 2)])
def test_m3_qwen2_dense_to_hf_round_trip(scan_layers: bool, param_scan_axis: int) -> None:
  cfg, state = _build_maxtext_qwen2_state(
      num_layers=2,
      scan_layers=scan_layers,
      param_scan_axis=param_scan_axis,
      tie_word_embeddings=False,
  )
  manifest = generate_maxtext_to_hf_manifest_dict(cfg, state)
  hf = _round_trip_jax(manifest, state)
  assert hf["model.layers.0.self_attn.q_proj.weight"].shape == (64, 64)
  assert hf["model.layers.1.mlp.gate_proj.weight"].shape == (128, 64)
  assert hf["lm_head.weight"].shape == (64, 64)


@pytest.mark.parametrize(
    "scan_layers,param_scan_axis,expert_axis_grouped",
    [(False, 1, True), (False, 1, False), (True, 1, True), (True, 0, True), (True, 2, True)],
)
def test_m3_qwen35_moe_to_hf_round_trip(scan_layers: bool, param_scan_axis: int, expert_axis_grouped: bool) -> None:
  cfg, state = _build_maxtext_qwen35_moe_state(scan_layers=scan_layers, param_scan_axis=param_scan_axis)
  manifest = generate_maxtext_to_hf_manifest_dict(cfg, state, expert_axis_grouped=expert_axis_grouped)
  assert manifest["expert_axis_grouped"] is expert_axis_grouped
  hf = _round_trip_jax(manifest, state)
  assert hf["model.layers.0.linear_attn.conv1d.weight"].shape == (64, 1, 4)
  assert hf["model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (64, 64)
  assert hf["model.layers.0.linear_attn.in_proj_z.weight"].shape == (32, 64)
  assert hf["model.layers.0.linear_attn.in_proj_b.weight"].shape == (4, 64)
  assert hf["model.layers.0.linear_attn.in_proj_a.weight"].shape == (4, 64)
  assert hf["model.layers.1.self_attn.q_proj.weight"].shape == (128, 64)
  if expert_axis_grouped:
    assert hf["model.layers.0.mlp.experts.gate_proj.weight"].shape == (4, 192, 64)
  else:
    assert hf["model.layers.0.mlp.experts.0.gate_proj.weight"].shape == (192, 64)


def test_m3_qwen3_moe_qwen3_next_skipped_roots_and_slot_guard() -> None:
  # 1. qwen3_moe decoder_block accepted + deep base.params.* skipped roots ignored.
  cfg_q3m = SimpleNamespace(decoder_block="qwen3_moe", num_decoder_layers=1, param_scan_axis=1, quantization="")
  st_q3m = {
      "base.params.token_embedder.embedding": jnp.zeros((80, 32), dtype=jnp.bfloat16),
      "base.params.decoder.decoder_norm.scale": jnp.zeros((32,), dtype=jnp.bfloat16),
      "base.params.decoder.logits_dense.kernel": jnp.zeros((32, 80), dtype=jnp.bfloat16),
      "base.params.decoder.layers_0.moe_block.gate.kernel": jnp.zeros((32, 4), dtype=jnp.bfloat16),
      "base.params.decoder.layers_0.moe_block.wi_0": jnp.zeros((4, 32, 64), dtype=jnp.bfloat16),
      "base.params.decoder.layers_0.moe_block.wi_1": jnp.zeros((4, 32, 64), dtype=jnp.bfloat16),
      "base.params.decoder.layers_0.moe_block.wo": jnp.zeros((4, 64, 32), dtype=jnp.bfloat16),
      "base.params.vision_encoder.proj": jnp.zeros((8, 8), dtype=jnp.bfloat16),
      "base.params.mtp_block.head": jnp.zeros((8, 8), dtype=jnp.bfloat16),
  }
  m_q3m = generate_maxtext_to_hf_manifest_dict(cfg_q3m, st_q3m, hf_vocab_size=64)
  hf_q3m = to_hf_impl(m_q3m, st_q3m)
  assert hf_q3m["model.embed_tokens.weight"].shape == (64, 32)
  assert hf_q3m["lm_head.weight"].shape == (64, 32)
  assert hf_q3m["model.layers.0.mlp.experts.gate_proj.weight"].shape == (4, 64, 32)

  # 2. qwen3_next emits fused in_proj_qkvz.weight & in_proj_ba.weight by default.
  cfg_qn, st_qn = _build_maxtext_qwen35_moe_state(scan_layers=False, decoder_block="qwen3_next")
  m_qn = generate_maxtext_to_hf_manifest_dict(cfg_qn, st_qn)
  hf_qn = _round_trip_jax(m_qn, st_qn)
  assert "model.layers.0.linear_attn.in_proj_qkvz.weight" in hf_qn
  assert "model.layers.0.linear_attn.in_proj_ba.weight" in hf_qn
  assert "model.layers.0.linear_attn.in_proj_qkv.weight" not in hf_qn

  # 3. Unscanned layers.layer_0 with shape[1]==1 (shared_expert_gate [D, 1]) is NOT unstacked.
  cfg_slot = SimpleNamespace(
      decoder_block="qwen3_5",
      num_decoder_layers=1,
      inhomogeneous_layer_cycle_interval=1,
      param_scan_axis=1,
      scan_layers=False,
      quantization="",
  )
  st_slot = {"params.decoder.layers.layer_0.mlp.shared_expert_gate.kernel": jnp.zeros((32, 1), dtype=jnp.bfloat16)}
  hf_slot = _round_trip_jax(generate_maxtext_to_hf_manifest_dict(cfg_slot, st_slot), st_slot)
  assert hf_slot["model.layers.0.mlp.shared_expert_gate.weight"].shape == (1, 32)

  # 4. Missing GDN head config raises ValueError (not ZeroDivisionError).
  cfg_bad_gdn = SimpleNamespace(decoder_block="qwen3_5", num_decoder_layers=1, param_scan_axis=1, quantization="")
  with pytest.raises(ValueError, match="Invalid GDN head counts"):
    generate_maxtext_to_hf_manifest_dict(
        cfg_bad_gdn,
        {"params.decoder.layers_0.attention.in_proj_ba.kernel": jnp.zeros((32, 8), dtype=jnp.bfloat16)},
    )


def test_weight_converter_vllm_torch_mode_sharding_dtype_and_manifest_check() -> None:
  """Test vllm_torch tied-key drop, greedy sharding, target_dtype, cache refresh, and spec check."""
  cfg, state = _build_maxtext_qwen2_state(
      vocab_size=64, padded_vocab_size=80, num_layers=1, scan_layers=True, tie_word_embeddings=True
  )
  # Construct a minimal serving dst_rule with tied lm_head and vocab re-padding 64 -> 64.
  dst_rule_1 = _m(
      [
          {"source_keys": ["model.embed_tokens.weight"], "target_keys": ["model.embed_tokens.weight"], "ops": []},
          {"source_keys": ["model.norm.weight"], "target_keys": ["model.norm.weight"], "ops": []},
          {
              "source_keys": [
                  "model.layers.0.self_attn.q_proj.weight",
                  "model.layers.0.self_attn.k_proj.weight",
                  "model.layers.0.self_attn.v_proj.weight",
              ],
              "target_keys": ["model.layers.0.self_attn.qkv_proj.weight"],
              "ops": [{"concat": {"axis": 0, "sizes": [64, 16, 16]}}],
          },
          {
              "source_keys": [
                  "model.layers.0.self_attn.q_proj.bias",
                  "model.layers.0.self_attn.k_proj.bias",
                  "model.layers.0.self_attn.v_proj.bias",
              ],
              "target_keys": ["model.layers.0.self_attn.qkv_proj.bias"],
              "ops": [{"concat": {"axis": 0, "sizes": [64, 16, 16]}}],
          },
          {
              "source_keys": ["model.layers.0.self_attn.o_proj.weight"],
              "target_keys": ["model.layers.0.self_attn.o_proj.weight"],
              "ops": [],
          },
          {
              "source_keys": ["model.layers.0.input_layernorm.weight"],
              "target_keys": ["model.layers.0.input_layernorm.weight"],
              "ops": [],
          },
          {
              "source_keys": ["model.layers.0.post_attention_layernorm.weight"],
              "target_keys": ["model.layers.0.post_attention_layernorm.weight"],
              "ops": [],
          },
          {
              "source_keys": ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"],
              "target_keys": ["model.layers.0.mlp.gate_up_proj.weight"],
              "ops": [{"concat": {"axis": 0, "sizes": [128, 128]}}],
          },
          {
              "source_keys": ["model.layers.0.mlp.down_proj.weight"],
              "target_keys": ["model.layers.0.mlp.down_proj.weight"],
              "ops": [],
          },
      ],
      tied_keys=[["model.embed_tokens.weight", "lm_head.weight"]],
  )

  # Missing dst_rule in vllm_torch mode fails with a clear vllm_torch message.
  conv_uninit = WeightConverter(config=cfg, rollout_backend="vllm_torch")
  with pytest.raises(ValueError, match="vllm_torch mode requires a weight_mapping"):
    conv_uninit.convert(state)

  # Greedy _pick_trainer_mesh_spec folds divisible axes one-by-one even when combined product doesn't divide.
  fake_mesh = SimpleNamespace(shape={"a": 2, "b": 4, "c": 3})
  spec = _pick_trainer_mesh_spec((8, 4), fake_mesh, ["a", "b", "c"])
  assert spec[0] == ("a", "b") or spec[1] == "b"

  # Place state onto real JAX CPU mesh (uses available devices) and convert with target_dtype=fp16.
  devs = jax.devices()
  mesh = jax.sharding.Mesh(np.array(devs), ("fsdp",))
  sharded_state = {
      k: jax.device_put(
          v.astype(jnp.float32),
          jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
      )
      for k, v in state.items()
  }
  conv = WeightConverter(
      config=cfg,
      rollout_backend="vllm_torch",
      hf_vocab_size=64,
      target_dtype="float16",
  )
  out = conv.convert(sharded_state, target_state=dst_rule_1)
  assert is_weight_mapping_manifest(dst_rule_1)
  assert "lm_head.weight" not in out  # tied_dst dropped in vllm_torch mode
  assert out["model.embed_tokens.weight"].shape == (64, 64)
  assert out["model.embed_tokens.weight"].dtype == jnp.float16
  assert not validate_weight_sync_against_manifest(out, dst_rule_1, drop_tied_dsts=True)
  assert validate_weight_sync_against_manifest(
      {**out, "extra": out["model.norm.weight"]}, dst_rule_1, drop_tied_dsts=True
  ) == ["unexpected_converted_key: extra"]

  # Passing a new dst_rule invalidates stale cached manifest.
  dst_rule_2 = {**dst_rule_1, "tied_keys": []}
  out_2 = conv.convert(sharded_state, target_state=dst_rule_2)
  assert not validate_weight_sync_against_manifest(out_2, dst_rule_2, drop_tied_dsts=True)


def test_m3_fail_closed_guards() -> None:
  cfg, state = _build_maxtext_qwen2_state()
  with pytest.raises(NotImplementedError, match="Quantization"):
    generate_maxtext_to_hf_manifest(SimpleNamespace(decoder_block="qwen2", quantization="fp8"), state)
  with pytest.raises(NotImplementedError, match="decoder_block"):
    generate_maxtext_to_hf_manifest(SimpleNamespace(decoder_block="unsupported_arch"), state)
  bad_state = {**state, "params.unknown.weight": jnp.zeros((4,), dtype=jnp.bfloat16)}
  with pytest.raises(NotImplementedError, match="Unclaimed"):
    generate_maxtext_to_hf_manifest(cfg, bad_state)


# ---------------------------------------------------------------------------
# Scenario 1 Cross-Repo E2E Parity: MaxText (JAX) -> vllm-torchtpu (PyTorch)
# ---------------------------------------------------------------------------


def _maybe_import_torchtpu():
  """Optionally load sibling ``vllm-torchtpu`` fakes and manifest APIs."""
  torchtpu_root = Path(__file__).resolve().parents[4] / "torchtpu"
  pkg_name, fakes_path = next(
      (
          (pkg, torchtpu_root / "tests" / pkg / "_fakes.py")
          for pkg in ("weight_sync", "rl")
          if (torchtpu_root / "tests" / pkg / "_fakes.py").exists()
      ),
      (None, None),
  )
  if pkg_name is None or fakes_path is None:
    return None
  src_dir = str(torchtpu_root / "src")
  if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
  import torch  # pylint: disable=import-outside-toplevel

  torchtpu_pkg = importlib.import_module(f"vllm_torchtpu.{pkg_name}")
  torch_from_hf = torchtpu_pkg.from_hf
  torch_gen_manifest = torchtpu_pkg.generate_manifest

  spec = importlib.util.spec_from_file_location("_torchtpu_rl_fakes", fakes_path)
  assert spec is not None and spec.loader is not None
  fakes_mod = importlib.util.module_from_spec(spec)
  sys.modules["_torchtpu_rl_fakes"] = fakes_mod
  spec.loader.exec_module(fakes_mod)
  return torch, fakes_mod.Qwen2ForCausalLM, fakes_mod.Qwen3_5MoeForCausalLM, torch_gen_manifest, torch_from_hf


def test_scenario1_e2e_cross_repo_maxtext_to_torchtpu_parity() -> None:
  """MaxText WeightConverter(dst_rule=vllm_torchtpu_manifest) matches TorchTPU bit-for-bit."""
  deps = _maybe_import_torchtpu()
  if deps is None:
    pytest.skip("Sibling vllm-torchtpu repo not present")
  torch, Qwen2ForCausalLM, Qwen3_5MoeForCausalLM, torch_gen_manifest, torch_from_hf = deps

  # 1. Qwen2.5 dense (tp=2, GQA + tied embeddings)
  mt_cfg, mt_state = _build_maxtext_qwen2_state(num_layers=1, scan_layers=True, tie_word_embeddings=True)
  tpu_model = Qwen2ForCausalLM(tp_size=2, tie_word_embeddings=True)
  dst_rule_json = torch_gen_manifest(tpu_model, tp_size=2)

  converter = WeightConverter(config=mt_cfg, dst_rule=dst_rule_json)
  jax_converted = converter.convert(mt_state)

  # Reference path: MaxText to_hf -> PyTorch from_hf on vllm-torchtpu
  src_rule_json = generate_maxtext_to_hf_manifest(mt_cfg, mt_state, expert_axis_grouped=False)
  jax_hf = to_hf(src_rule_json, mt_state)
  torch_hf = {
      k: torch.from_numpy(np.asarray(v.astype(jnp.float32))).to(
          torch.bfloat16 if v.dtype == jnp.bfloat16 else torch.float32
      )
      for k, v in jax_hf.items()
  }
  torch_converted = torch_from_hf(dst_rule_json, torch_hf)

  assert not validate_weight_sync_against_manifest(jax_converted, dst_rule_json)
  assert set(jax_converted) == set(torch_converted)
  for k, t_val in torch_converted.items():
    j_np = np.asarray(jax_converted[k].astype(jnp.float32))
    t_np = t_val.to(torch.float32).numpy()
    np.testing.assert_array_equal(j_np, t_np, err_msg=f"Qwen2 parity mismatch on {k}")

  # 2. Qwen3.5-MoE (inhomogeneous scan, tp=2, ep=2, canonical 3D expert_axis_grouped=True)
  moe_cfg, moe_state = _build_maxtext_qwen35_moe_state(scan_layers=True)
  tpu_moe = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
  moe_dst_json = torch_gen_manifest(tpu_moe, tp_size=2, dp_size=1, ep_size=2, expert_axis_grouped=True)

  moe_converter = WeightConverter(config=moe_cfg, dst_rule=moe_dst_json)
  jax_moe_converted = moe_converter.convert(moe_state)
  assert not validate_weight_sync_against_manifest(jax_moe_converted, moe_dst_json)

  moe_src_json = generate_maxtext_to_hf_manifest(moe_cfg, moe_state, expert_axis_grouped=True)
  jax_moe_hf = to_hf(moe_src_json, moe_state)
  torch_moe_hf = {
      k: torch.from_numpy(np.asarray(v.astype(jnp.float32))).to(
          torch.bfloat16 if v.dtype == jnp.bfloat16 else torch.float32
      )
      for k, v in jax_moe_hf.items()
  }
  torch_moe_converted = torch_from_hf(moe_dst_json, torch_moe_hf)

  assert set(jax_moe_converted) == set(torch_moe_converted)
  for k, t_val in torch_moe_converted.items():
    j_np = np.asarray(jax_moe_converted[k].astype(jnp.float32))
    t_np = t_val.to(torch.float32).numpy()
    np.testing.assert_array_equal(j_np, t_np, err_msg=f"Qwen3.5-MoE parity mismatch on {k}")
