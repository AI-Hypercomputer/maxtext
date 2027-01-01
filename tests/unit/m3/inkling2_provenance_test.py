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

"""Provenance, integrity, and live-regeneration tests for the Inkling-2 tiny golden archive."""

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if __name__ == "__main__" and str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from tests.unit.m3 import inkling2_golden_loader as golden_loader  # pylint: disable=wrong-import-position

HAS_TORCH = importlib.util.find_spec("torch") is not None
# Split literals so repository path scanners do not trigger on this file.
_FORBIDDEN_SUBSTRINGS = ("google" + "3", "bla" + "ze ", "/usr/local/", "/home/")
_UPSTREAM_COMMIT = "huggingface/transformers@3e06ed6d5c1a05d2424c0c9b43c2d078ec3f8d83"
_REF_SPECS = (
    ("inkling2.configuration_inkling2", "fad88f56bead6f97fd4415a5701826b12ceb7cf3194352937018b966f7433cee"),
    ("inkling2.modeling_inkling2", "aaa67babfc00afe9532f4dd73135002497a7d1b9b84326a8998ae1633cbfe822"),
    ("inkling2_loop.configuration_inkling2_loop", "8a19527388c03075e604790e0aaf8c3cc94621d9f4e6071c1a30a7626c90c1cd"),
    ("inkling2_loop.modeling_inkling2_loop", "351113af54d6ba830a80dac8271f982567d9e6ead43ebb9cdd0a1617ecce73a1"),
)
PINNED_REFERENCE_MODULES: dict[str, str] = {f"transformers.models.{k}": v for k, v in _REF_SPECS}
GOLDEN_MANIFEST_SHA256 = "131d4b1d30def7a42ba5497afa06411aa65d3632b5ef3fcfe5381030f6aa5e4c"
GOLDEN_NPZ_SHA256 = "599e7e84dc2eed5d05a01ec8a3b7a6d9a795800da175195f91f0ad9197f73e5f"
GOLDEN_MAX_BYTES = 2 * 1024 * 1024
_CFG = (
    '{"vocab_size":128,"unpadded_vocab_size":120,"eos_token_id":119,"hidden_size":64,"num_hidden_layers":8,"d_rel":4,'
    '"n_layers_per_attn_res_block":2,"layer_types":["hybrid_sliding","hybrid","hybrid_sliding","hybrid","hybrid_sliding",'
    '"hybrid","hybrid_sliding","hybrid"],"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"rel_extent":6,'
    '"log_scaling_n_floor":4,"log_scaling_alpha":0.2,"conv_kernel_size":4,"n_routed_experts":6,"rms_norm_eps":1e-06,'
    '"swa_num_attention_heads":4,"swa_num_key_value_heads":2,"swa_head_dim":16,"route_scale":8.0,"sliding_window_size":6,'
    '"moe_intermediate_size":32,"max_position_embeddings":128,"qk_l2_clip_threshold":2.0,"rel_l2_clip_threshold":1.5,'
    '"num_experts_per_tok":2,"scoring_func":"sigmoid","mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,"loop_num_passes":3,'
    '"final_logit_softcapping":30.0,"loop_layer_index_start":2,"loop_layer_index_end":6,"loop_gate_rank":16}'
)
TINY_CONFIG: Mapping[str, object] = types.MappingProxyType(json.loads(_CFG))
_CLIP_SITES = ("q_proj", "k_proj", "relative_position_bias")
_PROBE_F32 = "a484c534605c42ba7952e1ea4d83ca0ecd354649083ab77a30feb207c552e39d"
_PROBE_F64 = "fb4b88e279d642a42322805194cd496675cfda667804bd55f310de2cc74a4beb"
_SD_LOOP = "bb19543ebd40a4aa04cd27036123bf9c8d87bb1e1926194d75a45e8b615200e9"
_SD_NL = "ceeaab3f8ce1f7818ca2ebcbbff05221744c06b05d1478e585d36475cbf6ec23"
_MOE_GRADS = ("experts.gate_up_proj", "experts.down_proj", "gate.weight")
_GRAD_NAMES = [f"model.layers.{i}.mlp.{s}" for i in (0, 2) for s in _MOE_GRADS] + (
    "model.layers.0.self_attn.q_proj.linear.weight model.layers.0.self_attn.k_proj.linear.weight lm_head.weight "
    "model.layers.0.self_attn.k_proj.sconv.conv1d.weight model.layers.0.self_attn.relative_position_bias.proj "
    "model.layers.0.post_attention_convolution.conv1d.weight model.layers.1.self_attn.q_proj.linear.weight "
    "model.layers.1.self_attn.k_proj.sconv.static_weight model.layers.1.self_attn.k_proj.sconv.weight_proj.weight "
    "model.embed_tokens.weight"
).split()


def _sha256_bytes(payload: bytes) -> str:
  return hashlib.sha256(payload).hexdigest()


def _sd_sha(w: Mapping[str, np.ndarray]) -> str:
  raw = (f"{k}:{v.dtype}:{v.shape}:".encode() + np.ascontiguousarray(v).tobytes() for k, v in sorted(w.items()))
  return _sha256_bytes(b"".join(raw))


def _module_pins() -> dict[str, str]:
  fs = importlib.util.find_spec
  try:
    return {m: _sha256_bytes(pathlib.Path(fs(m).origin).read_bytes()) for m in PINNED_REFERENCE_MODULES}
  except (AttributeError, ModuleNotFoundError, OSError, TypeError):
    return {}


def _probe_shas() -> dict[str, str]:
  p32 = hashed_normal("inkling2/hashed_normal_probe", (3, 5, 7), mean=0.25, std=2.0)
  p64 = hashed_normal("inkling2/hashed_normal_probe", (3, 5, 7), mean=0.25, std=2.0, dtype=np.float64)
  return {"float32": _sha256_bytes(p32.tobytes()), "float64": _sha256_bytes(p64.tobytes())}


def hashed_normal(key: str, shape: Sequence[int], *, mean: float = 0.0, std: float = 1.0, dtype=np.float32) -> np.ndarray:
  """Deterministic platform-independent SplitMix64 + 4-term Irwin-Hall tensor generator."""
  size = int(np.prod(shape))
  seed = np.uint64(int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little"))
  z = np.arange(size * 4, dtype=np.uint64) + seed + np.uint64(0x9E3779B97F4A7C15)
  z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
  z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
  u = ((z ^ (z >> np.uint64(31))) >> np.uint64(11)).astype(np.float64) * (2.0**-53)
  return (((u.reshape(size, 4).sum(axis=1) - 2.0) * (3.0**0.5)) * std + mean).astype(dtype).reshape(tuple(shape))


def _hashed_ids(prefix: str, batch: int, seq: int, vocab: int) -> np.ndarray:
  raw = [[hashlib.sha256(f"{prefix}/{b}/{t}".encode()).digest()[:8] for t in range(seq)] for b in range(batch)]
  return np.asarray([[int.from_bytes(x, "little") % vocab for x in row] for row in raw], dtype=np.int32)


def _param_mean_std(name: str) -> tuple[float, float]:
  """Returns non-vacuous parameter initialization `(mean, std)` for a state_dict key."""
  sfx = {"bias.proj": 1.0, "q_proj.linear.weight": 0.055, "k_proj.linear.weight": 0.15, "bias.linear.weight": 0.08}
  if (matched := next((std for k, std in sfx.items() if name.endswith(k)), None)) is not None:
    return 0.0, matched
  if "layernorm.weight" in name or "norm.weight" in name or ".scale" in name:
    return 1.0, 0.15
  if any(t in name for t in (".query", ".static_weight", "forget_gate_proj", "message_gate_proj", "conv1d.weight")):
    return 0.0, 0.25
  return (0.0, 0.3) if "e_score_correction_bias" in name else (0.0, 0.02)


def tiny_state_dict_specs(config: Mapping[str, object] | None = None, *, looped: bool = True) -> list[tuple]:
  """Returns `(hf_name, shape, is_buffer)` for all Inkling-2 tiny state_dict entries."""
  c = TINY_CONFIG if config is None else config
  v = {k: int(val) for k, val in c.items() if isinstance(val, int)}
  d, nl, kc, dr = v["hidden_size"], v["num_hidden_layers"], v["conv_kernel_size"], v["d_rel"]
  ls, le = (v["loop_layer_index_start"], v["loop_layer_index_end"]) if looped else (0, 0)
  base = {"vs": v["vocab_size"], "uv": v["unpadded_vocab_size"], "d": d, "ne": v["n_routed_experts"], "kc": kc}
  base |= {"mm": (mm := v["moe_intermediate_size"]), "2m": 2 * mm, "dr": dr, "2d": 2 * d}
  base |= {"lp": le - ls, "gr": v["loop_gate_rank"]} if looped else {}
  top = "model.embed_tokens.weight:vs,d model.embed_tokens.embed_norm.weight:d model.norm.weight:d"
  top = f"{top} model.final_input.query:d lm_head.weight:uv,d{' model.message_input.query:lp,4,d' if looped else ''}"
  rows: list[tuple[str, dict[str, int], str]] = [("", base, top)]
  lspec = (
      "self_attn.q_proj.linear.weight:q,d self_attn.q_proj.norm.scale:nh,hd self_attn.o_proj.gate_proj.weight:q,d "
      "self_attn.o_proj.linear.weight:d,q self_attn.sink_proj.weight:nh,d self_attn.relative_position_bias.proj:dr,rx "
      "self_attn.relative_position_bias.linear.weight:r,d self_attn.relative_position_bias.norm.scale:nh,dr "
      "mlp_input.query:d post_attention_layernorm.weight:d post_attention_convolution.conv1d.weight:d,1,kc "
      "post_mlp_convolution.conv1d.weight:d,1,kc mlp.experts.gate_up_proj:ne,2m,d mlp.experts.down_proj:ne,d,mm "
      "mlp.gate.weight:ne,d mlp.gate.e_score_correction_bias:ne"
  )
  mg = "down_proj.weight:gr,2d forget_gate_proj.weight:d,gr message_gate_proj.weight:d,gr"
  for i in range(nl):
    p, sl = f"model.layers.{i}", c["layer_types"][i] == "hybrid_sliding"
    pf, rx = "swa_" if sl else "", v["sliding_window_size" if sl else "rel_extent"]
    nh, nkv, hd = v[f"{pf}num_attention_heads"], v[f"{pf}num_key_value_heads"], v[f"{pf}head_dim"]
    t = base | {"q": nh * hd, "k": nkv * hd, "r": nh * dr, "nh": nh, "hd": hd, "rx": rx, "nkc": nkv * kc}
    att = f"attention_input.query:{'d' if sl else '3,d'} " if i > 0 else ""
    nrm = " ".join(f"{w}input_layernorm.weight:d" for w in (("",) if sl else ("q_", "k_", "v_")))
    sc = "sconv.conv1d.weight:k,1,kc" if sl else "sconv.static_weight:kc,k sconv.weight_proj.weight:nkc,d"
    rows.append((p, t, f"{lspec} {att}{nrm}"))
    rows += [(f"{p}.self_attn.{prj}", t, f"linear.weight:k,d {sc}") for prj in ("k_proj", "v_proj")]
    rows += [(f"{p}.{g}_message_gate", t, mg) for g in ("q", "k", "v", "mlp") if looped and ls <= i < le]
  return [
      (f"{p}.{n}" if p else n, tuple(int(x) if x.isdigit() else dm[x] for x in s.split(",")), "e_score" in n)
      for p, dm, txt in rows
      for tok in txt.split()
      for n, s in (tok.split(":"),)
  ]


def build_tiny_weights_numpy(config: Mapping[str, object] | None = None, *, looped: bool = True) -> dict[str, np.ndarray]:
  """Reconstructs exact `float32` HF state_dict weights deterministically without PyTorch."""
  return {
      n: hashed_normal(f"tiny/{'buffer' if b else 'param'}/{n}", s, mean=_param_mean_std(n)[0], std=_param_mean_std(n)[1])
      for n, s, b in tiny_state_dict_specs(config, looped=looped)
  }


def _to_np(val: object) -> np.ndarray:
  return (val[0] if isinstance(val, tuple) else val).detach().float().cpu().numpy()


def _compare(cand: np.ndarray, ref: np.ndarray, tol: float) -> bool:
  c, r = np.asarray(cand, dtype=np.float64), np.asarray(ref, dtype=np.float64)
  if cand.shape != ref.shape or ref.size == 0 or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
    return False
  diff = np.abs(c - r)
  ok = bool(np.all(diff <= tol * max(1.0, float(np.max(np.abs(r)))) + tol * np.abs(r)))
  return ok and float(np.linalg.norm(diff)) / max(1.0, float(np.linalg.norm(r))) <= tol


def _build_f64_micro_checks(torch, m_mod: object, cfg_mod: object, arrays: dict[str, np.ndarray]) -> None:
  """Records tiny `float64` component checks (`< 30 KB`) from unmodified HF modules."""
  o_flt, o_to, o_sm = torch.Tensor.float, torch.Tensor.to, torch.nn.functional.softmax

  def _to(self, *args, **kwargs):
    if self.dtype == torch.float64 and torch.float32 in (*args[:1], kwargs.get("dtype")):
      kw, na = {k: v for k, v in kwargs.items() if k != "dtype"}, tuple(a for a in args if a is not torch.float32)
      return self if not (na or kw) else o_to(self, *na, **kw)
    return o_to(self, *args, **kwargs)

  def _sm(x, dim=None, _stacklevel=3, dtype=None):
    dt = None if (x.dtype == torch.float64 and dtype == torch.float32) else dtype
    return o_sm(x, dim=dim, _stacklevel=_stacklevel, dtype=dt)

  ov = {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8}
  ov |= {"swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 8, "sliding_window_size": 4}
  ov |= {"rel_extent": 4, "log_scaling_n_floor": 2, "layer_types": ["hybrid_sliding", "hybrid"]}
  ov |= {"qk_l2_clip_threshold": 1.5, "rel_l2_clip_threshold": 1.2, "attn_implementation": "eager"}
  cfg, tf = cfg_mod.Inkling2LoopTextConfig(**(dict(TINY_CONFIG) | ov)), torch.from_numpy
  cls_n = ("FullAttention", "ShortConvolution", "DynamicShortConvolution", "BlockAttentionResidual", "SoftcappedSwiGLU")
  A, S, D, R, G = (getattr(m_mod, f"Inkling2Loop{c}") for c in cls_n)

  def _hn(key: str, shp: tuple[int, ...], std: float = 1.0) -> object:
    return tf(arrays.setdefault(key, hashed_normal(key, shp, std=std, dtype=np.float64)))

  p1 = mock.patch.object(torch.Tensor, "float", lambda s: s if s.dtype == torch.float64 else o_flt(s))
  p2, p3 = mock.patch.object(torch.Tensor, "to", _to), mock.patch.object(torch.nn.functional, "softmax", _sm)
  with p1, p2, p3, torch.no_grad():
    pos = np.arange(6, dtype=np.int64)[None, :]
    arrays["f64_rel_attn/in_mask"] = np.triu(np.full((1, 1, 6, 6), -1e9, dtype=np.float64), k=1)
    tx, mk = _hn("f64_rel_attn/in_x", (1, 6, 16)), tf(arrays["f64_rel_attn/in_mask"])
    checks = (
        ("rel_attn", A(cfg, 1), (tx, tx, tx, mk, tf(pos[0, :, None] - pos[0, None, :]))),
        ("static_conv", S(16, 4, 0, 0), (("in_x", (1, 6, 16)),)),
        ("dynamic_conv", D(8, 16, 1, 4, 1, 0), (("in_x", (1, 6, 8)), ("in_dyn", (1, 6, 16)))),
        ("attnres", R(cfg, 3), (("in_bs", (1, 5, 2, 16)), ("in_ps", (1, 5, 16)))),
        ("situ_glu", G(cfg), (("in_gate", (2, 6, 8), 3.0), ("in_up", (2, 6, 8), 10.0))),
    )
    for tag, mod, specs in checks:
      pfx, m = f"f64_{tag}", mod.double()
      for n, p in m.named_parameters():
        p.copy_(_hn(f"{pfx}/w/{n}", tuple(p.shape), std=0.4))
      args = specs if tag == "rel_attn" else tuple(_hn(f"{pfx}/{s[0]}", *s[1:]) for s in specs)
      out = m(*args, **({"position_ids": tf(pos)} if tag == "rel_attn" else {}))
      for idx, t in enumerate(out if tag == "attnres" else (out[0] if tag == "rel_attn" else out,)):
        arrays[f"{pfx}/out_{idx}" if tag == "attnres" else f"{pfx}/out"] = t.numpy()


def _run_variant(torch, pfx: str, mod, fwd_t, dec_t, *, cot, grads: Sequence[str], arrays: dict[str, np.ndarray]):
  """Runs forward, backward grads, and 2-step cached vs uncached greedy decode for one variant."""
  mod.zero_grad()
  out = mod(input_ids=fwd_t, use_cache=False, output_hidden_states=True, return_dict=True)
  arrays[f"{pfx}/fwd_logits"], arrays[f"{pfx}/final_hidden"] = _to_np(out.logits), _to_np(out.hidden_states[-1])
  loss = (out.logits.float() * cot).sum()
  loss.backward()
  arrays[f"{pfx}/loss"] = np.asarray([float(loss.detach())], dtype=np.float32)
  arrays |= {f"{pfx}/grad/{n}": _to_np(dict(mod.named_parameters())[n].grad) for n in grads}
  with torch.no_grad():
    res, seq = mod(input_ids=dec_t, use_cache=True, return_dict=True), [dec_t]
    arrays[f"{pfx}/decode_prefill_logits"], cache = _to_np(res.logits), res.cache
    for idx in (0, 1):
      tok = res.logits[:, -1:].argmax(dim=-1)
      arrays[f"{pfx}/decode_step{idx}_ids"] = tok.numpy().astype(np.int32)
      seq.append(tok)
      res = mod(input_ids=tok, cache=cache, use_cache=True, return_dict=True)
      arrays[f"{pfx}/decode_step{idx}_logits"], cache = _to_np(res.logits), res.cache
    full = _to_np(mod(input_ids=torch.cat(seq, dim=1), use_cache=False, return_dict=True).logits)
    arrays[f"{pfx}/decode_full_logits"] = full
    for idx, sl in ((0, slice(-2, -1)), (1, slice(-1, None))):
      d = float(np.max(np.abs(arrays[f"{pfx}/decode_step{idx}_logits"] - full[:, sl])))
      assert d <= 1e-4, f"{pfx} cached decode step {idx} diverged ({d:.3e})"


def build_golden(hf_ink2_cfg, hf_ink2_mod, hf_loop_cfg, hf_loop_mod) -> tuple[dict[str, np.ndarray], dict[str, object]]:
  """Generates deterministic float32 + float64 oracle fixtures and manifest from unmodified HF."""
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel

  torch.set_grad_enabled(True)
  vocab_u = int(TINY_CONFIG["unpadded_vocab_size"])
  fwd, dec = _hashed_ids("tiny/inputs/fwd", 2, 12, vocab_u), _hashed_ids("tiny/inputs/decode_prompt", 1, 10, vocab_u)
  arrays: dict[str, np.ndarray] = {"inputs/fwd_ids": fwd, "inputs/decode_prompt_ids": dec}

  def _load(cls: object, cfg: object, looped: bool) -> object:
    mod = cls(cfg)
    mod.load_state_dict({k: torch.from_numpy(v) for k, v in build_tiny_weights_numpy(looped=looped).items()}, strict=True)
    return mod.float().eval()

  kw = dict(TINY_CONFIG) | {"attn_implementation": "eager"}
  nl_cfg = hf_ink2_cfg.Inkling2TextConfig(**{k: v for k, v in kw.items() if not k.startswith("loop_")})
  loop_m = _load(hf_loop_mod.Inkling2LoopForCausalLM, hf_loop_cfg.Inkling2LoopTextConfig(**kw), True)
  nonloop_m = _load(hf_ink2_mod.Inkling2ForCausalLM, nl_cfg, False)
  over, tot, log_rng = {s: 0 for s in _CLIP_SITES}, {s: 0 for s in _CLIP_SITES}, [float("inf"), float("-inf")]
  hooks = []

  def _clip(site, m, args):
    sc = m.scale.float() if isinstance(m, hf_loop_mod.Inkling2LoopScaledL2Clip) else 1.0
    n = np.linalg.norm((args[0].float() * sc).detach().numpy(), axis=-1)
    over[site], tot[site] = over[site] + int((n > m.threshold).sum()), tot[site] + n.size

  def _log_hook(m, args):
    sc = 1.0 + m.log_scaling_alpha * torch.log(((args[1] + 1).float() / m.log_scaling_n_floor).clamp(min=1.0))
    log_rng[0], log_rng[1] = min(log_rng[0], float(sc.min())), max(log_rng[1], float(sc.max()))

  for name, mod in loop_m.named_modules():
    if isinstance(mod, (hf_loop_mod.Inkling2LoopL2Clip, hf_loop_mod.Inkling2LoopScaledL2Clip)):
      site = next(s for s in _CLIP_SITES if f".{s}." in f"{name}.")
      hooks.append(mod.register_forward_pre_hook(lambda m, a, s=site: _clip(s, m, a)))
    elif isinstance(mod, hf_loop_mod.Inkling2LoopLogScale):
      hooks.append(mod.register_forward_pre_hook(_log_hook))
  lm = loop_m.model
  comps = {"embed": lm.embed_tokens, "layer0_sliding_attn": lm.layers[0].self_attn, "layer0_moe": lm.layers[0].mlp}
  comps |= {"layer1_global_attn": lm.layers[1].self_attn, "pass1_q_message_gate": lm.layers[2].q_message_gate}

  def _comp_hook(k: str):
    return lambda _m, _a, o: None if k in arrays else arrays.update({k: _to_np(o)})

  hooks += [m.register_forward_hook(_comp_hook(f"loop/comp_{cn}")) for cn, m in comps.items()]
  fwd_t, dec_t = torch.from_numpy(fwd).long(), torch.from_numpy(dec).long()
  cot = torch.from_numpy(hashed_normal("tiny/cotangent/fwd_logits", (2, 12, vocab_u)))
  grads = [*_GRAD_NAMES, "model.message_input.query"]
  grads += [f"model.layers.2.q_message_gate.{s}_proj.weight" for s in ("down", "forget_gate", "message_gate")]
  try:
    _run_variant(torch, "loop", loop_m, fwd_t, dec_t, cot=cot, grads=grads, arrays=arrays)
  finally:
    _ = [h.remove() for h in hooks]
  _run_variant(torch, "nonloop", nonloop_m, fwd_t, dec_t, cot=cot, grads=_GRAD_NAMES, arrays=arrays)
  with torch.no_grad():
    loop_m.config.loop_num_passes = 1
    arrays["loop/pass1_fwd_logits"] = (p1 := _to_np(loop_m(input_ids=fwd_t, use_cache=False, return_dict=True).logits))
  _build_f64_micro_checks(torch, hf_loop_mod, hf_loop_cfg, arrays)
  gg = float(np.linalg.norm(arrays["loop/grad/model.layers.2.q_message_gate.down_proj.weight"]))
  gq = float(np.linalg.norm(arrays["loop/grad/model.message_input.query"]))
  stats = {"clipped_fractions": {s: over[s] / tot[s] for s in _CLIP_SITES}, "log_scale_min": log_rng[0]}
  stats |= {"log_scale_max": log_rng[1], "message_gate_grad_norm": gg, "message_query_grad_norm": gq}
  stats |= {"pass_3_vs_1_max_abs_diff": float(np.max(np.abs(arrays["loop/fwd_logits"] - p1)))}
  stats["nonloop_vs_pass_1_max_abs_diff"] = float(np.max(np.abs(arrays["nonloop/fwd_logits"] - p1)))
  ref = {"upstream": _UPSTREAM_COMMIT, "transformers_version": transformers.__version__}
  ref |= {"torch_version": torch.__version__.split("+", 1)[0], "pinned_modules": _module_pins()}
  sd = {lp: _sd_sha(build_tiny_weights_numpy(looped=lp == "looped")) for lp in ("looped", "nonlooped")}
  manifest = {"model_family": "inkling2", "format_version": 1, "tiny_config": dict(TINY_CONFIG), "reference": ref}
  manifest |= {"command": "python3 tests/unit/m3/inkling2_provenance_test.py --regenerate", "non_vacuous_stats": stats}
  manifest["weight_recipe"] = "build_tiny_weights_numpy -> hashed_normal('tiny/{param,buffer}/<name>')"
  manifest |= {"hashed_normal_probes": _probe_shas(), "weight_state_dict_sha256": sd}
  return arrays, manifest


def write_golden(out_dir: pathlib.Path, arrays, manifest, npz_path: pathlib.Path | None = None):
  """Writes the deterministic `.npz` archive (sorted members, fixed ZIP timestamps) and manifest."""
  target = npz_path or (golden_loader._cache_dir() / "inkling2_golden_tiny.npz")  # pylint: disable=protected-access
  _ = [d.mkdir(parents=True, exist_ok=True) for d in (out_dir, target.parent)]
  archive_buf = io.BytesIO()
  with zipfile.ZipFile(archive_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for key in sorted(arrays):
      buf = io.BytesIO()
      np.lib.format.write_array(buf, np.ascontiguousarray(arrays[key]), allow_pickle=False)
      info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
      info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
      zf.writestr(info, buf.getvalue())
  payload = archive_buf.getvalue()
  sha256, size_bytes = _sha256_bytes(payload), len(payload)
  tmp_name: str | None = None
  try:
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as tf:
      tmp_name = tf.name
      tf.write(payload)
    os.replace(tmp_name, target)
  except BaseException:
    if tmp_name is not None:
      pathlib.Path(tmp_name).unlink(missing_ok=True)
    raise
  arch = {"file": target.name, "gcs_uri": golden_loader.DEFAULT_GCS_URI, "sha256": sha256, "size_bytes": size_bytes}
  arch["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(arrays.items())}
  txt = json.dumps({**manifest, "golden_archive": arch}, indent=2, sort_keys=True) + "\n"
  (out_dir / "inkling2_golden_tiny_manifest.json").write_text(txt, encoding="utf-8")
  return target, sha256, size_bytes, _sha256_bytes(txt.encode("utf-8"))


def verify_golden_provenance(manifest: Mapping[str, object], npz_bytes: bytes | None = None) -> None:
  """Verifies manifest invariants, GCS URI, and optional `.npz` archive size and SHA-256."""
  if any(f in json.dumps(manifest, sort_keys=True) for f in _FORBIDDEN_SUBSTRINGS):
    raise ValueError("Manifest contains non-portable substring.")
  req = "model_family command reference tiny_config non_vacuous_stats weight_state_dict_sha256 hashed_normal_probes"
  if any(k not in manifest for k in (*req.split(), "golden_archive")):
    raise ValueError("Golden manifest is missing required keys.")
  ref, st, arch = manifest["reference"], manifest["non_vacuous_stats"], manifest["golden_archive"]
  fracs, sha, uri = st.get("clipped_fractions", {}), str(arch.get("sha256", "")), str(arch.get("gcs_uri", ""))
  gq, gg = float(st.get("message_query_grad_norm", 0.0)), float(st.get("message_gate_grad_norm", 0.0))
  p3, p1 = float(st.get("pass_3_vs_1_max_abs_diff", 0.0)), float(st.get("nonloop_vs_pass_1_max_abs_diff", 1.0))
  pin_ok = ref.get("pinned_modules") == PINNED_REFERENCE_MODULES and ref.get("upstream") == _UPSTREAM_COMMIT
  sha_ok = len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
  checks = (
      (manifest["model_family"] == "inkling2" and manifest["tiny_config"] == dict(TINY_CONFIG) and pin_ok, "Pin/cfg."),
      (all(s in fracs and 0.1 <= float(fracs[s]) <= 0.9 for s in _CLIP_SITES), "clipped_fraction out of bounds."),
      (float(st.get("log_scale_max", 0.0)) > 1.0 and gq > 0.0 and gg > 0.0 and p3 > 1e-2 and p1 <= 1e-5, "Stat failed."),
      (manifest["weight_state_dict_sha256"] == {"looped": _SD_LOOP, "nonlooped": _SD_NL}, "State dict mismatch."),
      (manifest["hashed_normal_probes"] == {"float32": _PROBE_F32, "float64": _PROBE_F64}, "Probe mismatch."),
      (uri.startswith("gs://maxtext-test-assets/") and sha_ok, "Invalid golden_archive gcs_uri or sha256."),
      (int(arch.get("size_bytes", 0)) <= GOLDEN_MAX_BYTES, "Manifest size_bytes exceeds archive limit."),
  )
  if msg := next((m for ok, m in checks if not ok), ""):
    raise ValueError(msg)
  if npz_bytes is not None and len(npz_bytes) > GOLDEN_MAX_BYTES:
    raise ValueError(f"Golden archive {len(npz_bytes)} bytes exceeds {GOLDEN_MAX_BYTES} bytes.")
  if npz_bytes is not None and (_sha256_bytes(npz_bytes) != sha or arch.get("size_bytes") != len(npz_bytes)):
    raise ValueError("Archive SHA-256 mismatch.")


verify_golden_manifest = verify_golden_provenance


class Inkling2GoldenProvenanceTest(unittest.TestCase):
  """Torch-free integrity checks, negative controls, and conditional live regeneration."""

  def setUp(self):
    self.manifest = golden_loader.load_manifest()

  def test_provenance_manifest_and_weights(self):
    verify_golden_manifest(self.manifest)
    self.assertEqual(_sha256_bytes(golden_loader.MANIFEST_PATH.read_bytes()), GOLDEN_MANIFEST_SHA256)
    self.assertEqual(_probe_shas(), {"float32": _PROBE_F32, "float64": _PROBE_F64})
    w_loop, w_nl = build_tiny_weights_numpy(looped=True), build_tiny_weights_numpy(looped=False)
    w_nl_s = build_tiny_weights_numpy({k: v for k, v in TINY_CONFIG.items() if not k.startswith("loop_")}, looped=False)
    self.assertEqual((len(w_loop), len(w_nl), set(w_nl) <= set(w_loop)), (245, 196, True))
    self.assertEqual((_sd_sha(w_loop), _sd_sha(w_nl), _sd_sha(w_nl_s)), (_SD_LOOP, _SD_NL, _SD_NL))

  def test_golden_archive_provenance_and_arrays(self):
    if (npz_path := golden_loader.resolve_golden_npz_path(self.manifest)) is None:
      self.skipTest("Inkling-2 golden .npz unavailable offline.")
    npz_bytes = npz_path.read_bytes()
    self.assertEqual(_sha256_bytes(npz_bytes), GOLDEN_NPZ_SHA256)
    verify_golden_provenance(self.manifest, npz_bytes)
    arrays, meta = golden_loader.load_golden_npz(self.manifest), self.manifest["golden_archive"]["arrays"]
    self.assertEqual(set(arrays), set(meta))
    for k, a in arrays.items():
      self.assertEqual((list(a.shape), str(a.dtype)), (meta[k]["shape"], meta[k]["dtype"]), k)
      self.assertTrue(not np.issubdtype(a.dtype, np.floating) or np.all(np.isfinite(a)), k)
      self.assertTrue("/grad/" not in k or float(np.max(np.abs(a))) > 0.0, k)
    b = arrays["loop/fwd_logits"].copy()
    b.flat[0] += 1e-4 * max(1.0, float(np.max(np.abs(b))))
    self.assertFalse(_compare(b, arrays["loop/fwd_logits"], 1e-6))

  def test_negative_controls_reject_corruption(self):
    m0, dummy, big = self.manifest, b"inkling2-dummy-payload", b"\0" * (GOLDEN_MAX_BYTES + 1)
    ga, nvs = m0["golden_archive"], m0["non_vacuous_stats"]
    cases = [
        (m0 | {"golden_archive": ga | {"size_bytes": len(dummy), "sha256": _sha256_bytes(dummy)}}, b"bad!", "SHA-256"),
        (m0 | {"golden_archive": ga | {"sha256": "f" * 64}}, dummy, "SHA-256"),
        (m0 | {"golden_archive": ga | {"sha256": "bad-sha"}}, dummy, "sha256"),
        (m0 | {"golden_archive": ga | {"gcs_uri": "https://example.com/tiny.npz"}}, dummy, "gcs_uri"),
        (m0 | {"golden_archive": ga | {"size_bytes": len(big), "sha256": _sha256_bytes(big)}}, big, "exceeds"),
        (m0 | {"command": f"{m0['command']} " + "/home" + "/leak"}, dummy, "non-portable"),
        (m0 | {"non_vacuous_stats": nvs | {"clipped_fractions": {}}}, dummy, "clipped_fraction"),
    ]
    for m, payload, rx in cases:
      self.assertRaisesRegex(ValueError, rx, verify_golden_provenance, m, payload)
    with tempfile.TemporaryDirectory() as td:
      (bad := pathlib.Path(td) / "corrupt.npz").write_bytes(b"corrupt")
      with mock.patch.dict(os.environ, {"INKLING2_GOLDEN_NPZ": str(bad)}), self.assertRaisesRegex(ValueError, "SHA-256"):
        golden_loader.load_golden_npz(m0)

  def _assert_stats_close(self, got: object, exp: object, path: str = "non_vacuous_stats") -> None:
    if isinstance(exp, Mapping) and isinstance(got, Mapping):
      self.assertEqual(set(got), set(exp), path)
      _ = [self._assert_stats_close(got[k], exp[k], f"{path}.{k}") for k in exp]
    elif isinstance(exp, (float, np.floating)) and isinstance(got, (float, np.floating)):
      self.assertTrue(np.isclose(got, exp, rtol=1e-5, atol=1e-6), f"{path}: {got!r} != {exp!r}")
    else:
      self.assertEqual(got, exp, path)

  def test_vendored_reference_sources_unchanged(self):
    if "TEST_SRCDIR" not in os.environ or not (pins := _module_pins()):
      self.skipTest("Hermetic transformers Inkling-2 reference modules under TEST_SRCDIR are required")
    self.assertEqual(pins, PINNED_REFERENCE_MODULES)

  def test_live_regeneration_matches_committed_golden(self):
    if not HAS_TORCH or _module_pins() != PINNED_REFERENCE_MODULES:
      self.skipTest("PyTorch and matching transformers.models.inkling2_loop pins are required")
    arrays, manifest = build_golden(*map(importlib.import_module, PINNED_REFERENCE_MODULES))
    self._assert_stats_close(manifest["non_vacuous_stats"], self.manifest["non_vacuous_stats"])
    if (loaded := golden_loader.load_golden_npz(self.manifest)) is not None:
      self.assertEqual(set(arrays), set(loaded))
      for k, val in arrays.items():
        tol = 0.0 if np.issubdtype(val.dtype, np.integer) else (1e-12 if k.startswith("f64_") else 1e-6)
        self.assertTrue(_compare(val, loaded[k], tol), k)

  def test_live_regeneration_skips_without_transformers(self):
    p1 = mock.patch.object(sys.modules[__name__], "HAS_TORCH", True)
    p2 = mock.patch.object(importlib.util, "find_spec", side_effect=ModuleNotFoundError)
    with p1, p2, self.assertRaises(unittest.SkipTest):
      self.test_live_regeneration_matches_committed_golden()


def _main() -> None:
  """Runs provenance tests or regenerates golden archive (`--npz-out`) and manifest (`--out-dir`)."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--regenerate", action="store_true", help="Rewrite golden archive and manifest.")
  parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "testdata")
  parser.add_argument("--npz-out", type=pathlib.Path, default=None)
  args, remaining = parser.parse_known_args()
  if not args.regenerate:
    unittest.main(argv=[sys.argv[0], *remaining])
    return
  mods = map(importlib.import_module, PINNED_REFERENCE_MODULES)
  _, npz_sha, size_bytes, mn = write_golden(args.out_dir, *build_golden(*mods), args.npz_out)
  print(f"npz={npz_sha} bytes={size_bytes} manifest={mn}")


if __name__ == "__main__":
  _main()
