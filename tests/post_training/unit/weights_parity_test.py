# Copyright 2023–2027 Google LLC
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

"""Milestone 3 exit gate: bit-identical Qwen3.5 parity, chunking, dispatch count, and CPU HLO checks."""

from __future__ import annotations

import importlib
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from maxtext import weights
from maxtext.integration.vllm import serving_rules
from maxtext.integration.vllm import weight_converter
from maxtext.integration.vllm.torchax_converter import qwen35_moe

pytestmark = pytest.mark.post_training

_CONVERT_MOD = importlib.import_module(".convert", weights.__name__)
_COLLECTIVE_RE = re.compile(r"\b(all-gather|all-reduce)(?:-start)?\(")


def _make_mesh() -> jax.sharding.Mesh:
  devs = jax.devices()
  n = len(devs)
  shape = (2, n // 2) if n >= 2 else (1, 1)
  return jax.sharding.Mesh(np.array(devs[: shape[0] * shape[1]]).reshape(shape), ("fsdp", "tp"))


def _qwen35_cfg(
    model_name: str,
    *,
    num_experts: int,
    tp: int,
    scan_layers: bool = True,
    fp8_moe: bool = False,
    padded_moe_dim: int | None = None,
    moe_mlp_dim: int = 32,
    prefuse_moe: bool | None = None,
    backend: str = "maxtext",
) -> types.SimpleNamespace:
  """Returns a scaled-down Qwen3.5 config preserving coupled invariants (`head_dim=256`, `cycle=4`)."""
  return types.SimpleNamespace(
      model_name=model_name,
      decoder_block="qwen3_5",
      num_decoder_layers=8,
      base_num_decoder_layers=8,
      emb_dim=64,
      num_query_heads=4,
      num_kv_heads=2,
      base_num_kv_heads=2,
      head_dim=256,
      mlp_dim=64,
      moe_mlp_dim=moe_mlp_dim,
      base_moe_mlp_dim=moe_mlp_dim,
      padded_base_moe_mlp_dim=padded_moe_dim,
      vocab_size=128,
      num_experts=num_experts,
      shared_experts=1 if num_experts > 1 else 0,
      logits_via_embedding=False,
      inhomogeneous_layer_cycle_interval=4,
      param_scan_axis=1,
      scan_layers=scan_layers,
      dtype="bfloat16",
      weight_dtype="bfloat16",
      rollout_weight_dtype="bfloat16",
      rollout_backend=backend,
      rollout_tensor_parallelism=tp,
      kv_tp_size=1,
      moe_mlp_tp_size=tp if num_experts > 1 else 1,
      prefuse_moe_weights=num_experts > 1 if prefuse_moe is None else prefuse_moe,
      rollout_prefuse_moe_weights=prefuse_moe,
      fp8_moe=fp8_moe,
      rollout_fp8_moe=fp8_moe,
      fp4_moe=False,
      weight_block_size=None,
      unquantized_modules=(),
      vllm_additional_config=None,
      enable_dp_attention=False,
      enable_expert_parallel=False,
      gdn_num_key_heads=4,
      gdn_num_value_heads=4,
      gdn_key_head_dim=16,
      gdn_value_head_dim=16,
      gdn_conv_kernel_dim=4,
      use_multimodal=False,
  )


def _sharded_arr(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    dtype: np.dtype,
    mesh: jax.sharding.Mesh,
    pspec: jax.sharding.PartitionSpec,
) -> jax.Array:
  arr = rng.normal(scale=0.1, size=shape).astype(dtype)
  return jax.device_put(jnp.asarray(arr), jax.sharding.NamedSharding(mesh, pspec))


def _build_layer_subtree(
    rng: np.random.Generator,
    cfg: types.SimpleNamespace,
    mesh: jax.sharding.Mesh,
    *,
    is_global: bool,
    scan_dims: tuple[int, ...],
    tp_moe_sharded: bool,
) -> dict:
  """Builds one scanned (`local_layers` or `global_layer`) or unscanned decoder layer dict."""
  bf16 = np.dtype(ml_dtypes.bfloat16)
  n_scan = len(scan_dims)
  emb, nq, nkv, hd = cfg.emb_dim, cfg.num_query_heads, cfg.num_kv_heads, cfg.head_dim
  hk, hv, dk, dv = cfg.gdn_num_key_heads, cfg.gdn_num_value_heads, cfg.gdn_key_head_dim, cfg.gdn_value_head_dim
  conv_c, qkvz = 2 * hk * dk + hv * dv, 2 * hk * dk + 2 * hv * dv

  def leaf(pre: tuple[int, ...], post: tuple[int, ...], p_pre: tuple = (), p_post: tuple = (), dt=bf16):
    shape = (*pre, *scan_dims, *post)
    p = jax.sharding.PartitionSpec(*(p_pre or (None,) * len(pre)), *([None] * n_scan), *(p_post or (None,) * len(post)))
    return _sharded_arr(rng, shape, dt, mesh, p)

  if is_global:
    attn = {
        "attention": {
            "query": {"kernel": leaf((emb,), (nq, 2 * hd), ("fsdp",), ("tp", None))},
            "key": {"kernel": leaf((emb,), (nkv, hd), ("fsdp",), (None, None))},
            "value": {"kernel": leaf((emb,), (nkv, hd), ("fsdp",), (None, None))},
            "out": {"kernel": leaf((nq * hd,), (emb,), ("tp",), ("fsdp",))},
            "query_norm": {"scale": leaf((hd,), ())},
            "key_norm": {"scale": leaf((hd,), ())},
        }
    }
  else:
    attn = {
        "in_proj_qkvz": {"kernel": leaf((emb,), (qkvz,), ("fsdp",), ("tp",))},
        "in_proj_ba": {"kernel": leaf((emb,), (2 * hv,), ("fsdp",), ("tp",))},
        "conv1d": {"kernel": leaf((cfg.gdn_conv_kernel_dim,), (1, conv_c))},
        "A_log": leaf((hv,), (), dt=bf16),
        "dt_bias": leaf((hv,), ()),
        "norm": {"rms_norm": {"scale": leaf((dv,), ())}},
        "out_proj": {"kernel": leaf((hv * dv,), (emb,), ("tp",), ("fsdp",))},
    }

  if cfg.num_experts > 1:
    e, moe = cfg.num_experts, cfg.moe_mlp_dim
    # Keep MoE MLP axis unsharded when tp == 1 (Topology.from_config D49).
    moe_ax = "tp" if tp_moe_sharded else None
    mlp = {
        "routed_experts": {
            "gate": {"kernel": leaf((emb,), (e,), ("fsdp",), (None,))},
            "wi_0": leaf((e,), (emb, moe), (None,), ("fsdp", moe_ax)),
            "wi_1": leaf((e,), (emb, moe), (None,), ("fsdp", moe_ax)),
            "wo": leaf((e,), (moe, emb), (None,), (moe_ax, "fsdp")),
        },
        "shared_expert": {
            "wi_0": {"kernel": leaf((emb,), (moe,), ("fsdp",), (moe_ax,))},
            "wi_1": {"kernel": leaf((emb,), (moe,), ("fsdp",), (moe_ax,))},
            "wo": {"kernel": leaf((moe,), (emb,), (moe_ax,), ("fsdp",))},
        },
        "shared_expert_gate": {"kernel": leaf((emb,), (1,), ("fsdp",), (None,))},
    }
  else:
    mlp = {
        "wi_0": {"kernel": leaf((emb,), (cfg.mlp_dim,), ("fsdp",), ("tp",))},
        "wi_1": {"kernel": leaf((emb,), (cfg.mlp_dim,), ("fsdp",), ("tp",))},
        "wo": {"kernel": leaf((cfg.mlp_dim,), (emb,), ("tp",), ("fsdp",))},
    }

  return {
      "input_layernorm": {"scale": leaf((emb,), ())},
      "post_attention_layernorm": {"scale": leaf((emb,), ())},
      "attention": attn,
      "mlp": mlp,
  }


def _build_trainer_tree(cfg: types.SimpleNamespace, mesh: jax.sharding.Mesh, seed: int = 0) -> dict:
  """Builds a sharded Qwen3.5 trainer tree (scanned or unscanned) accepted by both planner and legacy."""
  rng = np.random.default_rng(seed)
  bf16 = np.dtype(ml_dtypes.bfloat16)
  tp_moe_sharded = cfg.rollout_tensor_parallelism > 1 and mesh.shape["tp"] > 1
  emb, vocab = cfg.emb_dim, cfg.vocab_size
  decoder: dict = {
      "decoder_norm": {"scale": _sharded_arr(rng, (emb,), bf16, mesh, jax.sharding.PartitionSpec(None))},
      "logits_dense": {"kernel": _sharded_arr(rng, (emb, vocab), bf16, mesh, jax.sharding.PartitionSpec("fsdp", "tp"))},
  }
  if cfg.scan_layers:
    cycle = cfg.inhomogeneous_layer_cycle_interval
    blocks = cfg.num_decoder_layers // cycle
    decoder["layers"] = {
        "local_layers": _build_layer_subtree(
            rng, cfg, mesh, is_global=False, scan_dims=(blocks, cycle - 1), tp_moe_sharded=tp_moe_sharded
        ),
        "global_layer": _build_layer_subtree(
            rng, cfg, mesh, is_global=True, scan_dims=(blocks,), tp_moe_sharded=tp_moe_sharded
        ),
    }
  else:
    for i in range(cfg.num_decoder_layers):
      is_global = (i + 1) % cfg.inhomogeneous_layer_cycle_interval == 0
      decoder[f"layers_{i}"] = _build_layer_subtree(
          rng, cfg, mesh, is_global=is_global, scan_dims=(), tp_moe_sharded=tp_moe_sharded
      )
  return {
      "base": {
          "token_embedder": {
              "embedding": _sharded_arr(rng, (vocab, emb), bf16, mesh, jax.sharding.PartitionSpec("tp", "fsdp"))
          },
          "decoder": decoder,
      }
  }


def _to_torchax_input_tree(trainer_tree: dict, cycle: int = 4) -> dict:
  """Test-only adapter slicing scanned `local_layers`/`global_layer` into `layer_{slot}` for TorchAX oracle."""
  dec = trainer_tree["base"]["decoder"]
  layers_out: dict = {}
  for slot in range(cycle - 1):
    layers_out[f"layer_{slot}"] = jax.tree_util.tree_map(
        lambda a, s=slot: jnp.take(a, s, axis=2), dec["layers"]["local_layers"]
    )
  layers_out[f"layer_{cycle - 1}"] = dec["layers"]["global_layer"]
  return {
      "base": {
          "token_embedder": trainer_tree["base"]["token_embedder"],
          "decoder": {
              "decoder_norm": dec["decoder_norm"],
              "logits_dense": dec["logits_dense"],
              "layers": layers_out,
          },
      }
  }


def _build_plan(
    cfg: types.SimpleNamespace,
    tree: dict,
    *,
    backend: str,
    layers_per_chunk: int | None = None,
) -> weights.Plan:
  """Builds a planner `Plan` for `backend` on `tree` without executing it."""
  spec = weights.ModelSpec.from_configs(cfg, {"vocab_size": cfg.vocab_size})
  src = weights.Layout.from_params(cfg, tree)
  topo = serving_rules.Topology.from_config(cfg, backend=backend)
  dst = serving_rules.rollout_layout(cfg, spec, topo, backend=backend, src=src if backend == "maxtext" else None)
  fam_rules = () if backend == "maxtext" else weights.rules_for(cfg.model_name, spec)
  return weights.build_plan(fam_rules, src, dst, layers_per_chunk=layers_per_chunk)


def _run_planner(
    cfg: types.SimpleNamespace,
    tree: dict,
    *,
    backend: str,
    layers_per_chunk: int | None = None,
) -> tuple[weights.Plan, dict[str, jax.Array]]:
  """Builds and executes a planner `Plan` for `backend` on `tree`."""
  plan = _build_plan(cfg, tree, backend=backend, layers_per_chunk=layers_per_chunk)
  out = weights.convert(plan, weights.source_from_tree(tree), weights.DictSink())
  return plan, out


def _assert_bit_identical(tc: absltest.TestCase, got: dict, ref: dict) -> None:
  """Asserts identical key sets, shapes, dtypes, and bit-for-bit array values."""
  tc.assertGreater(len(ref), 0)
  tc.assertEqual(set(got), set(ref))
  for k, ref_v in ref.items():
    got_v = got[k]
    tc.assertEqual(got_v.shape, ref_v.shape, f"shape mismatch on {k}")
    tc.assertEqual(np.dtype(got_v.dtype), np.dtype(ref_v.dtype), f"dtype mismatch on {k}")
    np.testing.assert_array_equal(np.asarray(got_v), np.asarray(ref_v), err_msg=f"value mismatch on {k}")


def _fp8_ordinal(q: np.ndarray) -> np.ndarray:
  """Maps sign-magnitude FP8 bit patterns to signed ordinals so adjacent representable values differ by 1."""
  bits = np.ascontiguousarray(q).view(np.uint8).astype(np.int16)
  return np.where(bits & 0x80, -(bits & 0x7F), bits & 0x7F)


def _assert_fp8_equivalent(tc: absltest.TestCase, got: dict, ref: dict, plain: dict) -> None:
  """Asserts FP8 leaves are within one FP8 step of `ref` and dequantize back to the unquantized `plain` leaves."""
  fp8_keys = [k for k, v in ref.items() if np.dtype(v.dtype) == np.dtype(ml_dtypes.float8_e4m3fn)]
  tc.assertGreater(len(fp8_keys), 0)
  loose = set(fp8_keys) | {f"{k}_scale" for k in fp8_keys}
  _assert_bit_identical(
      tc, {k: v for k, v in got.items() if k not in loose}, {k: v for k, v in ref.items() if k not in loose}
  )
  for k in fp8_keys:
    q_got, q_ref = np.asarray(got[k]), np.asarray(ref[k])
    s_got, s_ref = np.asarray(got[f"{k}_scale"]), np.asarray(ref[f"{k}_scale"])
    tc.assertEqual(
        (q_got.shape, q_got.dtype, s_got.shape, s_got.dtype), (q_ref.shape, q_ref.dtype, s_ref.shape, s_ref.dtype)
    )
    # bfloat16 keeps 8 significant bits, so two roundings of the same scale differ by under 2**-7 relative.
    np.testing.assert_allclose(s_got, s_ref, rtol=2.0**-7, err_msg=f"scale mismatch on {k}")
    tc.assertLessEqual(int(np.abs(_fp8_ordinal(q_got) - _fp8_ordinal(q_ref)).max()), 1, f"more than one FP8 step on {k}")
    q32 = q_got.astype(np.float32)
    err = np.abs(q32 * s_got - np.asarray(plain[k]).astype(np.float32))
    # float8_e4m3fn spacing is at most |q| / 8 for normals and 2**-9 for subnormals.
    tc.assertTrue(bool(np.all(err <= (np.abs(q32) / 8 + 2.0**-9) * s_got)), f"dequantized {k} is off the source weight")


class _StopForHlo(Exception):
  """Sentinel raised from mocked `_jit_compile` to capture `(fn, out_shardings)` without compiling."""


def _compile_vmap_group_hlo(grp, grp_srcs: list[jax.Array]) -> str:
  """Lowers and compiles a `scanned_source_vmap` group once without eager execution or `_JIT_CACHE` mutation."""
  captured: list[tuple] = []

  def _capture_jit(_key, fn, out_shardings):
    captured.append((fn, out_shardings))
    raise _StopForHlo()

  with mock.patch.object(_CONVERT_MOD, "_jit_compile", side_effect=_capture_jit):
    try:
      _CONVERT_MOD._exec_device_vmap(grp, grp_srcs, None)  # pylint: disable=protected-access
    except _StopForHlo:
      fn, out_sh = captured[0]
      jitted = jax.jit(fn) if out_sh is None else jax.jit(fn, out_shardings=out_sh)
      return jitted.lower(*grp_srcs).compile().as_text()
  raise AssertionError(f"Expected _exec_device_vmap to invoke _jit_compile for {grp.sources}")


class Qwen35WeightsParityTest(parameterized.TestCase):
  """Milestone 3 exit gate: bit-identical parity, chunking, dispatch count, and CPU HLO AllGather check."""

  @parameterized.named_parameters(
      ("qwen35_9b_tp2", "qwen3.5-9b", 1, 2, True, False, None, 32),
      ("qwen35_35b_tp1", "qwen3.5-35b-a3b", 4, 1, True, False, None, 32),
      ("qwen35_35b_tp2", "qwen3.5-35b-a3b", 4, 2, True, False, None, 32),
      ("qwen35_35b_tp4", "qwen3.5-35b-a3b", 4, 4, True, False, None, 32),
      ("qwen35_35b_unscanned_tp2", "qwen3.5-35b-a3b", 4, 2, False, False, None, 32),
      ("qwen35_35b_fp8_moe_tp2", "qwen3.5-35b-a3b", 4, 2, True, True, None, 32),
      ("qwen35_397b_padded_moe_tp2", "qwen3.5-397b-a17b", 4, 2, True, False, 48, 32),
  )
  def test_maxtext_parity_dense_and_moe_matrix(self, model_name, num_exp, tp, scan_l, fp8_moe, pad_dim, moe_dim):
    if pad_dim is not None and tp > 1 and len(jax.devices()) < tp:
      self.skipTest(f"padded MoE TP={tp} target template requires >= {tp} devices (got {len(jax.devices())})")
    mesh = _make_mesh()
    kwargs = {
        "num_experts": num_exp,
        "tp": tp,
        "scan_layers": scan_l,
        "padded_moe_dim": pad_dim,
        "moe_mlp_dim": moe_dim,
        # Legacy MaxTextToMaxTextConverter only prefuses scanned MoE layers.
        "prefuse_moe": num_exp > 1 and scan_l,
    }
    cfg = _qwen35_cfg(model_name, fp8_moe=fp8_moe, **kwargs)
    tree = _build_trainer_tree(cfg, mesh, seed=tp + int(fp8_moe))
    _, got = _run_planner(cfg, tree, backend="maxtext")

    legacy = weight_converter.MaxTextToMaxTextConverter(cfg)
    if pad_dim is not None and tp > 1:
      # Target-guided legacy path with TP NamedSharding on MoE leaves so legacy
      # selects per-shard padding matching Topology.moe_tp.
      ref_tree = legacy.convert(tree, target_state=_target_template_for_tp(got, tp))
    else:
      ref_tree = legacy.convert(tree)
    ref = weights.flatten_leaves(ref_tree, names=weights.Names.MAXTEXT)
    if fp8_moe:
      _, plain = _run_planner(_qwen35_cfg(model_name, fp8_moe=False, **kwargs), tree, backend="maxtext")
      _assert_fp8_equivalent(self, got, ref, plain)
    # On TPU, XLA rounds the bfloat16 FP8 scale division per fusion, so FP8 leaves match legacy bit-for-bit on CPU only.
    if not fp8_moe or jax.default_backend() == "cpu":
      _assert_bit_identical(self, got, ref)

  @parameterized.named_parameters(
      ("qwen35_35b_tp1", "qwen3.5-35b-a3b", 1),
      ("qwen35_35b_tp2", "qwen3.5-35b-a3b", 2),
      ("qwen35_35b_tp4", "qwen3.5-35b-a3b", 4),
      ("qwen35_397b_tp1", "qwen3.5-397b-a17b", 1),
      ("qwen35_397b_tp2", "qwen3.5-397b-a17b", 2),
      ("qwen35_397b_tp4", "qwen3.5-397b-a17b", 4),
  )
  def test_vllm_torchax_parity_35b_and_397b(self, model_name, tp):
    mesh = _make_mesh()
    cfg = _qwen35_cfg(model_name, num_experts=4, tp=tp, scan_layers=True, moe_mlp_dim=256, backend="vllm_torchax")
    tree = _build_trainer_tree(cfg, mesh, seed=10 + tp)
    _, got = _run_planner(cfg, tree, backend="vllm_torchax")

    legacy = qwen35_moe.Qwen35MaxTextToVLLMConverter(cfg, mesh)
    raw_ref = legacy.convert(_to_torchax_input_tree(tree))
    # Filter legacy duplicate flat aliases (qwen35_moe.py:313-314).
    ref = {
        k: v
        for k, v in raw_ref.items()
        if not (k.endswith(".mlp.experts.w13_weight") or k.endswith(".mlp.experts.w2_weight"))
    }
    _assert_bit_identical(self, got, ref)

  def test_layers_per_chunk_parity(self):
    mesh = _make_mesh()
    cfg_mt = _qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, tp=2, scan_layers=True, moe_mlp_dim=32)
    tree_mt = _build_trainer_tree(cfg_mt, mesh, seed=42)
    plan_full, got_full = _run_planner(cfg_mt, tree_mt, backend="maxtext", layers_per_chunk=None)
    plan_chunk, got_chunk = _run_planner(cfg_mt, tree_mt, backend="maxtext", layers_per_chunk=1)
    self.assertGreater(len(plan_chunk.groups), len(plan_full.groups))
    _assert_bit_identical(self, got_chunk, got_full)

  def test_planner_dispatch_count_le_legacy(self):
    mesh = _make_mesh()
    cfg_mt = _qwen35_cfg("qwen3.5-35b-a3b", num_experts=4, tp=2, scan_layers=True, moe_mlp_dim=32)
    tree_mt = _build_trainer_tree(cfg_mt, mesh, seed=42)
    plan_full = _build_plan(cfg_mt, tree_mt, backend="maxtext")
    planner_dispatches = sum(
        1 for g in plan_full.groups if g.mode == "scanned_source_vmap" or any(st.ops for st in g.stages)
    )
    legacy = weight_converter.MaxTextToMaxTextConverter(cfg_mt)
    orig_jit = jax.jit
    legacy_calls = 0

    def counting_jit(fn, **kw):
      compiled = orig_jit(fn, **kw)

      def wrapped(*a, **k):
        nonlocal legacy_calls
        legacy_calls += 1
        return compiled(*a, **k)

      return wrapped

    with mock.patch.object(jax, "jit", side_effect=counting_jit):
      legacy.convert(tree_mt)
    self.assertLessEqual(planner_dispatches, legacy_calls)

  def test_cpu_hlo_zero_unintended_collectives(self):
    mesh = _make_mesh()
    cfg_vx = _qwen35_cfg(
        "qwen3.5-35b-a3b", num_experts=4, tp=2, scan_layers=True, moe_mlp_dim=256, backend="vllm_torchax"
    )
    tree_vx = _build_trainer_tree(cfg_vx, mesh, seed=43)
    src_vx = weights.source_from_tree(tree_vx)
    plan_vx = _build_plan(cfg_vx, tree_vx, backend="vllm_torchax")
    checked_groups = 0
    for grp in plan_vx.groups:
      is_qkvz = any("in_proj_qkvz" in t for t in grp.targets)
      is_moe_fuse = any("w13_weight" in t for t in grp.targets)
      if not (is_qkvz or is_moe_fuse):
        continue
      checked_groups += 1
      hlo = _compile_vmap_group_hlo(grp, [src_vx[s] for s in grp.sources])
      self.assertIsNone(_COLLECTIVE_RE.search(hlo), f"Unexpected collective in HLO for {grp.sources}: {hlo[:500]}")
    self.assertGreaterEqual(checked_groups, 2)


def _target_template_for_tp(flat: dict[str, jax.Array], tp: int) -> dict:
  """Builds nested target ShapeDtypeStructs with TP NamedSharding on MoE leaves."""
  devs = jax.devices()
  usable = (len(devs) // tp) * tp
  if usable == 0:
    raise ValueError(f"Need at least {tp} JAX devices to build TP={tp} mesh, got {len(devs)}")
  tp_mesh = jax.sharding.Mesh(np.array(devs[:usable]).reshape(-1, tp), ("dp", "tp"))

  def _to_sds(path, v):
    leaf = path[-1].key
    sh = None
    if leaf == "wo":
      sh = jax.sharding.NamedSharding(tp_mesh, jax.sharding.PartitionSpec(None, "tp", None))
    elif leaf == "wi":
      sh = jax.sharding.NamedSharding(tp_mesh, jax.sharding.PartitionSpec(None, None, "tp"))
    return jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=sh)

  return jax.tree_util.tree_map_with_path(_to_sds, _unflatten_maxtext_targets(flat))


def _unflatten_maxtext_targets(flat: dict[str, jax.Array]) -> dict:
  """Rebuilds nested `decoder...` dict from flat `params-...` keys for legacy target-guided convert."""
  root: dict = {}
  for k, v in flat.items():
    parts = k.split("-")[1:]  # drop leading 'params'
    node = root
    for seg in parts[:-1]:
      node = node.setdefault(seg, {})
    node[parts[-1]] = v
  return root


if __name__ == "__main__":
  absltest.main()
