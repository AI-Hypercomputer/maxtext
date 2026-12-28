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

"""Trainer-side weight layout for Raiden sync into a PyTorch vLLM sampler (DeepSeek-V4).

Converts MaxText ``deepseek4`` trainer state (hybrid unscanned prefix layers
``decoder.layers_{0..K-1}`` plus scanned HCA/CSA blocks
``decoder.scanned_blocks.layers_{0,1}``) into global JAX arrays matching
``vllm-torchtpu``'s ``DeepseekV4ForCausalLM`` post-PWAL storage layout:

* Top-level: ``embed_tokens.weight``, ``norm.weight``, ``lm_head.weight``,
  ``hc_head_fn``, ``hc_head_base``, ``hc_head_scale``.
* Per-layer norms & mHC: ``attn_norm.weight``, ``ffn_norm.weight``,
  ``hc_{attn,ffn}_{fn,base,scale}``.
* Sparse MLA attention: ``attn.{q_norm,kv_norm}.weight``, ``attn.attn_sink``,
  per-channel FP8 linears (``attn.fused_wqa_wkv``, ``attn.wq_b``,
  transposed ``attn.wo_a``, ``attn.wo_b``) with 1-D FP32 ``weight_scale``.
* Compressors & CSA indexer: transposed BF16 ``compressor.fused_wkv_wgate.weight``,
  ``compressor.norm.weight``, FP32 ``compressor.ape``, plus CSA
  ``attn.indexer.{wq_b,weights_proj,compressor.*}``.
* MoE: ``ffn.gate.weight``, FP8 ``ffn.shared_experts.{gate_up_proj,down_proj}``,
  and K-major routed experts ``ffn.experts.routed_experts.{w13_weight,w2_weight}``
  quantized to native FP4 (``float4_e2m1fn`` + FP32 ``*_weight_scale``) or FP8
  (``float8_e4m3fn`` + FP32 ``*_weight_scale_inv``).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
import re
from typing import Any, Callable, Mapping, Sequence

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from maxtext.integration.vllm.convert_utils import pad_to_tpu_lanes

_LAYERS_N_RE = re.compile(r"^layers_(\d+)$")
_FP8_E4M3_DTYPE = jnp.dtype(jnp.float8_e4m3fn)
_FP4_E2M1_DTYPE = jnp.dtype(jnp.float4_e2m1fn)
_SKIPPED_ROOTS = ("vision_encoder", "visual", "audio_encoder", "mtp", "mtp_block")
_TOP_LEVEL_SRC_KEYS = (
    "token_embedder.embedding",
    "decoder.decoder_norm.scale",
    "decoder.logits_dense.kernel",
    "decoder.hc_head.hc_fn",
    "decoder.hc_head.hc_base",
    "decoder.hc_head.hc_scale",
)
_ROUTED_EXPERT_SUFFIXES = (
    "experts.routed_experts.w13_weight",
    "experts.routed_experts.w2_weight",
    "experts.routed_experts.w13_weight_scale",
    "experts.routed_experts.w2_weight_scale",
    "experts.routed_experts.w13_weight_scale_inv",
    "experts.routed_experts.w2_weight_scale_inv",
)
_SUBPATH_PREFIX_ALIASES: tuple[tuple[str, str], ...] = (
    ("self_attention.", "self_attn."),
    ("mlp.MoeBlock_0.", "moe."),
    ("mlp.routed_experts.", "moe."),
    ("mlp.shared_experts.", "shared_expert."),
)


@dataclass(frozen=True)
class _LayerPlan:
  layer_idx: int
  group_tag: str
  scan_indices: tuple[int, ...]
  key_map: dict[str, str]


def _normalize_subpath(subpath: str) -> str:
  for prefix, canonical in _SUBPATH_PREFIX_ALIASES:
    if subpath.startswith(prefix):
      return canonical + subpath[len(prefix) :]
  return subpath


def _to_pure_flat(src_pytree: Any) -> dict[str, jax.Array]:
  """Flattens an NNX/FrozenDict/dict parameter tree to stripped dotted keys."""
  if isinstance(src_pytree, nnx.State):
    src_pytree = src_pytree.filter(nnx.Param)
  if hasattr(src_pytree, "to_pure_dict"):
    src_pytree = src_pytree.to_pure_dict()
  elif hasattr(src_pytree, "unfreeze"):
    src_pytree = src_pytree.unfreeze()
  out: dict[str, jax.Array] = {}
  for key_tuple, val in traverse_util.flatten_dict(src_pytree).items():
    if isinstance(val, nnx.Variable) and not isinstance(val, nnx.Param):
      continue
    parts = [str(k) for k in key_tuple]
    while parts and parts[0] in ("base", "params", "model"):
      parts.pop(0)
    if parts and parts[-1] == "value":
      parts.pop()
    if not parts or parts[0] in _SKIPPED_ROOTS:
      continue
    out[".".join(parts)] = val.get_value() if isinstance(val, nnx.Variable) else val
  return out


def _multi_axis_out_sharding(mesh: Mesh | None, shape: tuple[int, ...], param_name: str = "") -> NamedSharding | None:
  """Assigns distinct trainer mesh axes across divisible tensor dimensions."""
  if mesh is None:
    return None
  priority = ("fsdp", "fsdp_transpose", "data", "stage", "tensor", "model", "expert")
  active = [axis for axis in mesh.axis_names if mesh.shape[axis] > 1]
  available = [axis for axis in priority if axis in active] + [axis for axis in active if axis not in priority]
  if not available or not shape:
    return NamedSharding(mesh, P())

  spec: list[str | None] = [None] * len(shape)
  used: set[str] = set()
  if param_name.endswith(_ROUTED_EXPERT_SUFFIXES) and "expert" in available:
    expert_size = int(mesh.shape["expert"])
    if shape[0] >= expert_size and shape[0] % expert_size == 0:
      spec[0] = "expert"
      used.add("expert")

  for dim in sorted(range(len(shape)), key=lambda d: shape[d], reverse=True):
    if spec[dim] is not None:
      continue
    for axis in available:
      axis_size = int(mesh.shape[axis])
      if axis not in used and shape[dim] >= axis_size and shape[dim] % axis_size == 0:
        spec[dim] = axis
        used.add(axis)
        break
  return NamedSharding(mesh, P(*spec))


def _quantize_fp8_linear(weight_out_in: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Quantizes `[n_out, n_in]` to transposed FP8 `[n_in, n_out]` + 1-D FP32 scale `[n_out]`."""
  weight_f32 = weight_out_in.astype(jnp.float32)
  fp8_finfo = jnp.finfo(jnp.float8_e4m3fn)
  fp8_min = jnp.float32(fp8_finfo.min)
  fp8_max = jnp.float32(fp8_finfo.max)
  abs_max = jnp.max(jnp.abs(weight_f32), axis=-1)
  scale = (abs_max * jnp.float32(1.0 / float(fp8_finfo.max))).astype(jnp.float32)
  inv_scale = jnp.where(scale == 0, jnp.float32(0.0), jnp.float32(1.0) / scale)
  w_q = jnp.clip(weight_f32 * inv_scale[:, None], fp8_min, fp8_max).astype(jnp.float8_e4m3fn).T
  return w_q, scale


def _quantize_moe_kmajor(
    weight_e_k_n: jax.Array,
    *,
    block_size: int,
    use_fp4: bool,
) -> tuple[jax.Array, jax.Array]:
  """Quantizes K-major `[E, K, N]` routed expert weights to FP4 or FP8 + 4-D FP32 scales."""
  num_experts, k_dim, n_dim = weight_e_k_n.shape
  if use_fp4:
    eff_block = min(block_size, k_dim)
    if k_dim % eff_block != 0:
      raise ValueError(f"MoE contracting dim K={k_dim} is not divisible by block_size={eff_block}.")
    num_k_blocks = k_dim // eff_block
    w_bf16 = jax.lax.optimization_barrier(weight_e_k_n.astype(jnp.bfloat16))
    w_f32 = w_bf16.astype(jnp.float32)
    q_max = jnp.float32(jnp.finfo(jnp.float4_e2m1fn).max)
    q_min = -q_max
    q_dtype = _FP4_E2M1_DTYPE
  else:
    # DeepSeek-V4 FP8 routed experts on vllm-torchtpu use per-channel scales [E, 1, 1, N].
    eff_block = k_dim
    num_k_blocks = 1
    w_f32 = weight_e_k_n.astype(jnp.float32)
    fp8_finfo = jnp.finfo(jnp.float8_e4m3fn)
    q_max = jnp.float32(fp8_finfo.max)
    q_min = jnp.float32(fp8_finfo.min)
    q_dtype = _FP8_E4M3_DTYPE

  blocked = w_f32.reshape(num_experts, num_k_blocks, eff_block, n_dim)
  abs_max = jnp.max(jnp.abs(blocked), axis=2, keepdims=True)
  scale = (abs_max / q_max).astype(jnp.float32)
  inv_scale = jnp.where(scale == 0, jnp.float32(0.0), jnp.float32(1.0) / scale)
  q_blocked = jnp.clip(blocked * inv_scale, q_min, q_max)
  return q_blocked.reshape(num_experts, k_dim, n_dim).astype(q_dtype), scale


class DeepSeek4VllmTorchLayout:
  """Streams MaxText DeepSeek-V4 trainer state into ``vllm-torchtpu`` Raiden layout."""

  def __init__(
      self,
      config: Any,
      mesh: Mesh | None,
      sampler_tp: int = 1,
      *,
      fp8_moe: bool | None = None,
      fp4_moe: bool | None = None,
      moe_weight_block_size: int | None = None,
      target_dtype: Any = jnp.bfloat16,
  ) -> None:
    if int(sampler_tp) != 1:
      raise NotImplementedError(
          f"DeepSeek4VllmTorchLayout currently supports sampler_tp=1 (DP/EP rollout), got sampler_tp={sampler_tp}."
      )
    self.config = config
    self.mesh = mesh
    self.default_dtype = jnp.dtype(target_dtype)
    self.num_layers = int(config.num_decoder_layers)
    self.scan_axis = int(config.param_scan_axis)
    self.emb_dim = int(config.emb_dim)
    scaled_moe_dim = getattr(config, "moe_mlp_dim", None)
    raw_moe_dim = scaled_moe_dim if (scaled_moe_dim is not None and int(scaled_moe_dim) > 0) else config.base_moe_mlp_dim
    self.moe_mlp_dim = int(raw_moe_dim)
    self.fp8_moe = (
        bool(getattr(config, "fp8_moe", False) or getattr(config, "rollout_fp8_moe", False))
        if fp8_moe is None
        else bool(fp8_moe)
    )
    self.fp4_moe = (not self.fp8_moe) if fp4_moe is None else bool(fp4_moe)
    if self.fp8_moe and self.fp4_moe:
      raise ValueError("Cannot enable both fp8_moe and fp4_moe on DeepSeek4VllmTorchLayout.")
    cfg_blk = getattr(config, "moe_weight_block_size", None)
    self.moe_block_size = int(moe_weight_block_size or cfg_blk or 512)
    self._jit_cache: dict[tuple[Any, ...], Callable[..., dict[str, jax.Array]]] = {}

  def _run_jitted(
      self,
      cache_key: tuple[Any, ...],
      fn: Callable[..., dict[str, jax.Array]],
      *args: jax.Array,
  ) -> dict[str, jax.Array]:
    full_key = (cache_key, self.mesh)
    jitted = self._jit_cache.get(full_key)
    if jitted is None:
      abstract_out = jax.eval_shape(fn, *args)
      out_shardings = (
          {k: _multi_axis_out_sharding(self.mesh, tuple(v.shape), param_name=k) for k, v in abstract_out.items()}
          if self.mesh is not None
          else None
      )
      jitted = jax.jit(fn, out_shardings=out_shardings) if out_shardings is not None else jax.jit(fn)
      self._jit_cache[full_key] = jitted
    return jitted(*args)

  def _plan_layer_sources(self, flat_src: Mapping[str, jax.Array]) -> list[_LayerPlan]:
    unscanned: dict[int, dict[str, str]] = {}
    scanned: dict[str, dict[str, str]] = {}
    for full_key in flat_src:
      if not full_key.startswith("decoder."):
        continue
      head, sep, tail = full_key[len("decoder.") :].partition(".")
      if not sep:
        continue
      m_unscanned = _LAYERS_N_RE.match(head)
      if m_unscanned:
        unscanned.setdefault(int(m_unscanned.group(1)), {})[_normalize_subpath(tail)] = full_key
      elif head == "scanned_blocks":
        sub_head, sub_sep, sub_tail = tail.partition(".")
        if sub_sep and _LAYERS_N_RE.match(sub_head):
          scanned.setdefault(sub_head, {})[_normalize_subpath(sub_tail)] = full_key

    plans: list[_LayerPlan] = []
    for idx in sorted(unscanned):
      km = unscanned[idx]
      comp_tag = (
          "csa"
          if "self_attn.csa_compressor.kv_proj.kernel" in km
          else ("hca" if "self_attn.hca_compressor.kv_proj.kernel" in km else "none")
      )
      plans.append(_LayerPlan(idx, f"dsv4_unscanned_{comp_tag}", (), km))
    num_prefix = len(unscanned)
    if "layers_0" in scanned:
      for s_idx, layer_idx in enumerate(range(num_prefix, self.num_layers, 2)):
        plans.append(_LayerPlan(layer_idx, "dsv4_scanned_hca", (s_idx,), scanned["layers_0"]))
    if "layers_1" in scanned:
      for s_idx, layer_idx in enumerate(range(num_prefix + 1, self.num_layers, 2)):
        plans.append(_LayerPlan(layer_idx, "dsv4_scanned_csa", (s_idx,), scanned["layers_1"]))
    if not plans:
      raise ValueError(f"Could not locate DeepSeek-V4 decoder layers; sample keys: {sorted(flat_src)[:10]}")
    plans.sort(key=lambda pl: pl.layer_idx)
    return plans

  def _convert_compressor(
      self,
      p: Mapping[str, jax.Array],
      src_prefix: str,
      dst_prefix: str,
      out: dict[str, jax.Array],
  ) -> None:
    kv_k = p[f"{src_prefix}.kv_proj.kernel"]
    gate_k = p[f"{src_prefix}.gate_proj.kernel"]
    # Post-PWAL `transpose_wkv_wgate()` layout: [H, head_dim + gate_dim] (BF16).
    out[f"{dst_prefix}.fused_wkv_wgate.weight"] = jnp.concatenate([kv_k, gate_k], axis=-1).astype(self.default_dtype)
    out[f"{dst_prefix}.norm.weight"] = p[f"{src_prefix}.kv_norm.scale"].astype(self.default_dtype)
    out[f"{dst_prefix}.ape"] = p[f"{src_prefix}.position_bias"].astype(jnp.float32)

  def _convert_layer_params(self, p: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    out: dict[str, jax.Array] = {
        "attn_norm.weight": p["pre_self_attention_layer_norm.scale"].astype(self.default_dtype),
        "ffn_norm.weight": p["post_self_attention_layer_norm.scale"].astype(self.default_dtype),
    }

    for src_mod, dst_pfx in (("mhc_attention", "hc_attn"), ("mhc_mlp", "hc_ffn")):
      alpha_parts = [
          t.reshape(-1, t.shape[-1]) if t.ndim == 3 else t
          for t in (p[f"{src_mod}.pre_alpha"], p[f"{src_mod}.post_alpha"], p[f"{src_mod}.res_alpha"])
      ]
      out[f"{dst_pfx}_fn"] = jnp.concatenate(alpha_parts, axis=-1).T.astype(jnp.float32)
      out[f"{dst_pfx}_base"] = jnp.concatenate(
          [p[f"{src_mod}.pre_beta"], p[f"{src_mod}.post_beta"], p[f"{src_mod}.res_beta"].reshape(-1)],
          axis=-1,
      ).astype(jnp.float32)
      out[f"{dst_pfx}_scale"] = jnp.concatenate(
          [
              jnp.atleast_1d(p[f"{src_mod}.pre_alpha_scale"]),
              jnp.atleast_1d(p[f"{src_mod}.post_alpha_scale"]),
              jnp.atleast_1d(p[f"{src_mod}.res_alpha_scale"]),
          ],
          axis=-1,
      ).astype(jnp.float32)

    out["attn.q_norm.weight"] = p["self_attn.q_norm.scale"].astype(self.default_dtype)
    out["attn.kv_norm.weight"] = p["self_attn.kv_norm.scale"].astype(self.default_dtype)
    out["attn.attn_sink"] = p["self_attn.sinks"].astype(jnp.float32)

    wkv_k = p["self_attn.wkv.kernel"].reshape(self.emb_dim, -1)
    fused_wqa_wkv = jnp.concatenate([p["self_attn.wq_a.kernel"].T, wkv_k.T], axis=0)
    out["attn.fused_wqa_wkv.weight"], out["attn.fused_wqa_wkv.weight_scale"] = _quantize_fp8_linear(fused_wqa_wkv)

    wq_b = p["self_attn.wq_b.kernel"]
    out["attn.wq_b.weight"], out["attn.wq_b.weight_scale"] = _quantize_fp8_linear(wq_b.reshape(wq_b.shape[0], -1).T)

    o_a = p["self_attn.o_a_proj.kernel"]
    o_a_out_in = jnp.transpose(o_a, (0, 2, 1)).reshape(o_a.shape[0] * o_a.shape[2], o_a.shape[1])
    out["attn.wo_a.weight"], out["attn.wo_a.weight_scale"] = _quantize_fp8_linear(o_a_out_in)

    o_b = p["self_attn.o_b_proj.kernel"].reshape(-1, self.emb_dim).T
    out["attn.wo_b.weight"], out["attn.wo_b.weight_scale"] = _quantize_fp8_linear(o_b)

    if "self_attn.csa_compressor.kv_proj.kernel" in p:
      self._convert_compressor(p, "self_attn.csa_compressor", "attn.compressor", out)
      self._convert_compressor(p, "self_attn.csa_compressor.indexer", "attn.indexer.compressor", out)
      idx_q = p["self_attn.csa_compressor.indexer.q_proj.kernel"]
      out["attn.indexer.wq_b.weight"], out["attn.indexer.wq_b.weight_scale"] = _quantize_fp8_linear(
          idx_q.reshape(idx_q.shape[0], -1).T
      )
      out["attn.indexer.weights_proj.weight"] = p["self_attn.csa_compressor.indexer.weights_proj.kernel"].T.astype(
          self.default_dtype
      )
    elif "self_attn.hca_compressor.kv_proj.kernel" in p:
      self._convert_compressor(p, "self_attn.hca_compressor", "attn.compressor", out)

    out["ffn.gate.weight"] = p["moe.gate.kernel"].T.astype(self.default_dtype)
    if "shared_expert.wi_0.kernel" in p:
      shared_gu = jnp.concatenate([p["shared_expert.wi_0.kernel"].T, p["shared_expert.wi_1.kernel"].T], axis=0)
      out["ffn.shared_experts.gate_up_proj.weight"], out["ffn.shared_experts.gate_up_proj.weight_scale"] = (
          _quantize_fp8_linear(shared_gu)
      )
      out["ffn.shared_experts.down_proj.weight"], out["ffn.shared_experts.down_proj.weight_scale"] = (
          _quantize_fp8_linear(p["shared_expert.wo.kernel"].T)
      )

    inter_i = self.moe_mlp_dim
    aligned_i = pad_to_tpu_lanes(inter_i)
    if "moe.wi" in p:
      wi = p["moe.wi"]
      half = wi.shape[-1] // 2
      gate_e, up_e = wi[:, :, :inter_i], wi[:, :, half : half + inter_i]
    else:
      gate_e, up_e = p["moe.wi_0"][:, :, :inter_i], p["moe.wi_1"][:, :, :inter_i]
    wo_e = p["moe.wo"][:, :inter_i, :]
    if aligned_i > inter_i:
      pad_i = aligned_i - inter_i
      gate_e = jnp.pad(gate_e, ((0, 0), (0, 0), (0, pad_i)))
      up_e = jnp.pad(up_e, ((0, 0), (0, 0), (0, pad_i)))
      wo_e = jnp.pad(wo_e, ((0, 0), (0, pad_i), (0, 0)))
    w13_raw = jnp.concatenate([gate_e, up_e], axis=-1)

    exp_pfx = "ffn.experts.routed_experts."
    if self.fp4_moe or self.fp8_moe:
      s_suf = "weight_scale" if self.fp4_moe else "weight_scale_inv"
      out[exp_pfx + "w13_weight"], out[exp_pfx + f"w13_{s_suf}"] = _quantize_moe_kmajor(
          w13_raw, block_size=self.moe_block_size, use_fp4=self.fp4_moe
      )
      out[exp_pfx + "w2_weight"], out[exp_pfx + f"w2_{s_suf}"] = _quantize_moe_kmajor(
          wo_e, block_size=self.moe_block_size, use_fp4=self.fp4_moe
      )
    else:
      out[exp_pfx + "w13_weight"] = w13_raw.astype(self.default_dtype)
      out[exp_pfx + "w2_weight"] = wo_e.astype(self.default_dtype)
    return out

  def convert(self, src_pytree: Any) -> dict[str, Any]:
    """Converts MaxText DeepSeek-V4 state into a nested dict of ``nnx.Param``s."""
    flat_src = _to_pure_flat(src_pytree)
    layer_plans = self._plan_layer_sources(flat_src)
    result_flat: dict[tuple[str, ...], Any] = {}

    top_keys = [k for k in _TOP_LEVEL_SRC_KEYS if k in flat_src]

    def _top_fn(*arrs: jax.Array) -> dict[str, jax.Array]:
      p = dict(zip(top_keys, arrs))
      out: dict[str, jax.Array] = {}
      if "token_embedder.embedding" in p:
        out["embed_tokens.weight"] = p["token_embedder.embedding"].astype(self.default_dtype)
      if "decoder.decoder_norm.scale" in p:
        out["norm.weight"] = p["decoder.decoder_norm.scale"].astype(self.default_dtype)
      if "decoder.logits_dense.kernel" in p:
        out["lm_head.weight"] = p["decoder.logits_dense.kernel"].T.astype(self.default_dtype)
      if "decoder.hc_head.hc_fn" in p:
        hc_fn = p["decoder.hc_head.hc_fn"]
        if hc_fn.ndim == 3:
          hc_fn = hc_fn.reshape(-1, hc_fn.shape[-1])
        out["hc_head_fn"] = hc_fn.T.astype(jnp.float32)
      if "decoder.hc_head.hc_base" in p:
        out["hc_head_base"] = p["decoder.hc_head.hc_base"].astype(jnp.float32)
      if "decoder.hc_head.hc_scale" in p:
        out["hc_head_scale"] = jnp.atleast_1d(p["decoder.hc_head.hc_scale"]).astype(jnp.float32)
      return out

    top_outs = self._run_jitted(("top", tuple(top_keys)), _top_fn, *[flat_src[k] for k in top_keys])
    for k in top_keys:
      flat_src.pop(k, None)
    for out_name, arr in top_outs.items():
      result_flat[tuple(out_name.split("."))] = nnx.Param(arr)

    last_step = {src_k: step for step, pl in enumerate(layer_plans) for src_k in pl.key_map.values()}
    for step_idx, plan in enumerate(layer_plans):
      sub_names = sorted(plan.key_map)

      def _layer_fn(*all_args: jax.Array, _sub_names: list[str] = sub_names) -> dict[str, jax.Array]:
        arrs = all_args[: len(_sub_names)]
        idx_scalars = all_args[len(_sub_names) :]
        sliced: dict[str, jax.Array] = {}
        for sub_k, val in zip(_sub_names, arrs):
          cur = val
          for idx_val in idx_scalars:
            cur = jax.lax.dynamic_index_in_dim(cur, idx_val, axis=self.scan_axis, keepdims=False)
          sliced[sub_k] = cur
        return self._convert_layer_params(sliced)

      call_args = [flat_src[plan.key_map[s]] for s in sub_names] + [jnp.int32(i) for i in plan.scan_indices]
      cache_key = (plan.group_tag, tuple(sub_names), len(plan.scan_indices))
      layer_outs = self._run_jitted(cache_key, _layer_fn, *call_args)

      for src_key in plan.key_map.values():
        if last_step.get(src_key) == step_idx:
          flat_src.pop(src_key, None)
      prefix = f"layers.{plan.layer_idx}."
      for sub_out, arr in layer_outs.items():
        result_flat[tuple((prefix + sub_out).split("."))] = nnx.Param(arr)

    flat_src.clear()
    gc.collect()
    return traverse_util.unflatten_dict(result_flat)
