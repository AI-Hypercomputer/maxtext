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

"""Typed bidirectional weight-conversion rules, ModelSpec, Family, and Protocol src_rule compiler."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, TypeAlias

import numpy as np

from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LayoutRule, Names

__all__ = [
    "Add",
    "Concat",
    "Drop",
    "Family",
    "LayoutRule",
    "ModelSpec",
    "Names",
    "PermuteConv",
    "QueryScale",
    "Reshape",
    "RopePermute",
    "Rule",
    "Split",
    "Step",
    "Synthesize",
    "Tie",
    "Tower",
    "Transpose",
    "Unpad",
    "WeightConverter",
    "WeightRenaming",
    "src_rule",
]

Tower: TypeAlias = Literal["language", "vision", "audio", "mtp"]

_OMITTED_SRC_RULE_OPS = frozenset({"quantize_fp8", "assert_zero_tail"})
_CORE_OP_NAMES = frozenset(name for name, _ in ops.VALID_OP_SIGNATURES)
_SHAPE_NEUTRAL_OPS = frozenset({"scale", "cast", "add"})


@dataclasses.dataclass(frozen=True)
class Step:
  """Typed bidirectional tensor transformation lowered eagerly to wire-form primitive ops."""

  name: str
  to_hf: tuple[ops.Op, ...]
  to_maxtext: tuple[ops.Op, ...]
  lora_effect: Any = None


def _structural_step(name: str, to_hf_ops: Sequence[ops.Op]) -> Step:
  for op in to_hf_ops:
    ops.validate(op)
  fwd = tuple(to_hf_ops)
  return Step(name=name, to_hf=fwd, to_maxtext=tuple(ops.invert(fwd)))


def Transpose(axes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("transpose", ({"transpose": {"axes": [int(a) for a in axes]}},))


def PermuteConv(axes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("permute_conv", ({"transpose": {"axes": [int(a) for a in axes]}},))


def Reshape(src_shape: Sequence[int], dst_shape: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step(
      "reshape",
      ({"reshape": {"src_shape": [int(d) for d in src_shape], "dst_shape": [int(d) for d in dst_shape]}},),
  )


def Split(axis: int, sizes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("split", ({"split": {"axis": int(axis), "sizes": [int(s) for s in sizes]}},))


def Concat(axis: int, sizes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("concat", ({"concat": {"axis": int(axis), "sizes": [int(s) for s in sizes]}},))


def Unpad(axis: int, sizes: Sequence[int]) -> Step:  # pylint: disable=invalid-name
  return _structural_step("unpad", ({"unpad": {"axis": int(axis), "sizes": [int(s) for s in sizes]}},))


def RopePermute(src_shape: Sequence[int], head_dim: int, axis: int = -1) -> Step:  # pylint: disable=invalid-name
  """Interleaved MaxText RoPE -> concatenated HF RoPE (and exact inverse) with concrete positive dims."""
  shape = [int(d) for d in src_shape]
  if not shape or min(shape) <= 0:
    raise PlanError("invalid_rule", [f"RopePermute requires positive concrete src_shape, got {shape!r}"])
  if head_dim <= 0 or head_dim % 2 != 0:
    raise PlanError("invalid_rule", [f"RopePermute requires positive even head_dim, got {head_dim}"])
  norm_axis = axis % len(shape)
  if shape[norm_axis] != head_dim:
    raise PlanError("invalid_rule", [f"RopePermute axis {axis} has size {shape[norm_axis]} != head_dim {head_dim}"])
  half = head_dim // 2
  before, after = shape[:norm_axis], shape[norm_axis + 1 :]
  split_shape = [*before, half, 2, *after]
  perm_shape = [*before, 2, half, *after]
  perm = list(range(len(split_shape)))
  perm[norm_axis], perm[norm_axis + 1] = perm[norm_axis + 1], perm[norm_axis]
  return _structural_step(
      "rope_permute",
      (
          {"reshape": {"src_shape": shape, "dst_shape": split_shape}},
          {"transpose": {"axes": perm}},
          {"reshape": {"src_shape": perm_shape, "dst_shape": shape}},
      ),
  )


def QueryScale(head_dim: int) -> Step:  # pylint: disable=invalid-name
  """Exact per-direction float32 query scaling matching legacy param_mapping.scale_query_layer."""
  if head_dim <= 0:
    raise PlanError("invalid_rule", [f"QueryScale requires positive head_dim, got {head_dim}"])
  fwd_factor = float(np.float32(np.sqrt(head_dim)))
  rev_factor = float(np.float32(1.0 / np.sqrt(head_dim)))
  return Step(
      name="query_scale",
      to_hf=({"scale": {"factor": fwd_factor}},),
      to_maxtext=({"scale": {"factor": rev_factor}},),
  )


def Add(value: float) -> Step:  # pylint: disable=invalid-name
  if not math.isfinite(float(value)):
    raise PlanError("invalid_rule", [f"Add requires finite value, got {value!r}"])
  val = float(value)
  return Step(name="add", to_hf=({"add": {"value": val}},), to_maxtext=({"add": {"value": -val}},))


@dataclasses.dataclass(frozen=True)
class WeightRenaming:
  """Pure 1-to-1 rename between canonical MaxText and canonical HF parameter names."""

  maxtext: str
  hf: str
  tower: Tower = dataclasses.field(default="language", kw_only=True)
  optional: bool = dataclasses.field(default=False, kw_only=True)


@dataclasses.dataclass(frozen=True)
class WeightConverter:
  """Bidirectional M-to-N tensor conversion rule between MaxText and HF (or `__tmp__:*` chains)."""

  maxtext: tuple[str, ...]
  hf: tuple[str, ...]
  steps: tuple[Step, ...]
  tower: Tower = dataclasses.field(default="language", kw_only=True)
  optional: bool = dataclasses.field(default=False, kw_only=True)

  def __init__(
      self,
      maxtext: str | Sequence[str],
      hf: str | Sequence[str],
      steps: Sequence[Step],
      *,
      tower: Tower = "language",
      optional: bool = False,
  ) -> None:
    mt_tuple = (maxtext,) if isinstance(maxtext, str) else tuple(maxtext)
    hf_tuple = (hf,) if isinstance(hf, str) else tuple(hf)
    object.__setattr__(self, "maxtext", mt_tuple)
    object.__setattr__(self, "hf", hf_tuple)
    object.__setattr__(self, "steps", tuple(steps))
    object.__setattr__(self, "tower", tower)
    object.__setattr__(self, "optional", optional)


@dataclasses.dataclass(frozen=True)
class Tie:
  """Directional weight tying rule: suppresses source side or aliases/re-reads target side."""

  side: Names
  name: str
  same_as: str


@dataclasses.dataclass(frozen=True)
class Drop:
  """Explicitly drops a key on `side` with an auditable reason."""

  side: Names
  name: str
  reason: str
  optional: bool = dataclasses.field(default=False, kw_only=True)


@dataclasses.dataclass(frozen=True)
class Synthesize:
  """Emits a zero-source constant tensor on `side`."""

  side: Names
  name: str
  shape: tuple[int, ...]
  dtype: np.dtype[Any]
  fill: float


Rule: TypeAlias = WeightRenaming | WeightConverter | Tie | Drop | Synthesize


@dataclasses.dataclass(frozen=True)
class Family:
  """Static metadata record for one model family's pure-Python weight rules."""

  name: str
  rules: Callable[[ModelSpec], list[Rule]]
  model_names: tuple[str, ...]
  test_configs: tuple[str, ...]

  def __post_init__(self) -> None:
    if not callable(self.rules):
      raise PlanError("invalid_rule", [f"Family {self.name!r} must have a non-None callable rules builder"])


def _normalize_weight_dtype(raw: Any) -> np.dtype[Any]:
  unwrapped = getattr(raw, "value", raw)
  if unwrapped is None:
    return np.dtype(np.float32)
  if isinstance(unwrapped, str):
    if unwrapped in ops.SUPPORTED_DTYPES:
      return ops.np_dtype(unwrapped)
    return np.dtype(unwrapped)
  return np.dtype(unwrapped)


def _normalize_block_size(raw: Any) -> int | None:
  """Normalizes `weight_block_size` (None, int, [b], or [b, b]) to `int | None`."""
  if raw is None:
    return None
  vals = tuple(raw) if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else (raw,)
  if len(vals) not in (1, 2) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in vals):
    raise PlanError("invalid_rule", [f"Invalid weight_block_size: {raw!r}"])
  if len(vals) == 2 and vals[0] != vals[1]:
    raise PlanError("invalid_rule", [f"Asymmetric weight_block_size {raw!r} is unsupported"])
  return vals[0]


def _cfg_int(cfg: Any, *names: str, default: int = 0) -> int:
  for name in names:
    val = getattr(cfg, name, None)
    if val is not None:
      return int(val)
  return default


def _hf_get(hf_cfg: Any, section: str | None, key: str, default: Any = None) -> Any:
  """Reads `key` from an HF config section (mapping or object), returning `default` when absent."""
  if hf_cfg is None:
    return default
  target = hf_cfg
  if section is not None:
    sub = hf_cfg.get(section) if isinstance(hf_cfg, Mapping) else getattr(hf_cfg, section, None)
    # Only text keys may live at the top level of a flat config; a missing tower section means no tower.
    if sub is None and section != "text_config":
      return default
    target = hf_cfg if sub is None else sub
  if isinstance(target, Mapping):
    return target.get(key, default)
  return getattr(target, key, default)


def _validate_fp8_block_dims(spec: ModelSpec) -> None:
  """Raises `quant_block_indivisible` when blockwise-FP8 dims violate `weight_block_size` alignment."""
  if spec.weight_dtype != ops.np_dtype("float8_e4m3fn") or spec.weight_block_size is None:
    return
  b = spec.weight_block_size
  dims: list[tuple[str, int]] = [
      ("emb_dim", spec.emb_dim),
      ("mlp_dim", spec.mlp_dim),
      ("head_dim", spec.head_dim),
      ("num_query_heads * head_dim", spec.num_query_heads * spec.head_dim),
  ]
  if spec.num_experts > 1:
    dims.append(("moe_mlp_dim", spec.moe_mlp_dim))
  gdn_heads: list[tuple[str, int]] = []
  if spec.gdn_num_key_heads > 0:
    key_dim = spec.gdn_num_key_heads * spec.gdn_key_head_dim
    val_dim = spec.gdn_num_value_heads * spec.gdn_value_head_dim
    dims.extend([("gdn_value_dim", val_dim), ("gdn_qkvz_dim", 2 * key_dim + 2 * val_dim)])
    gdn_heads = [("gdn_key_head_dim", spec.gdn_key_head_dim), ("gdn_value_head_dim", spec.gdn_value_head_dim)]
  # DenseGeneral/RoutedMoE leave dims < b unblocked; only dims >= b require divisibility.
  bad = [f"{name}={d} not divisible by weight_block_size={b}" for name, d in dims if d >= b and d % b != 0]
  bad.extend(
      f"{name}={d} must be >= and divisible by weight_block_size={b}" for name, d in gdn_heads if d < b or d % b != 0
  )
  if bad:
    raise PlanError("quant_block_indivisible", bad)


def _extract_hf_inactive_depths(hf_cfg: Any) -> tuple[int | None, int | None, int | None]:
  """Returns HF-side `(vision, mtp, audio)` depths, each None when the HF config omits it."""
  if hf_cfg is None:
    return None, None, None
  v_depth = _hf_get(hf_cfg, "vision_config", "depth", None)
  if v_depth is None:
    v_depth = _hf_get(hf_cfg, "vision_config", "num_hidden_layers", None)
  mtp = _hf_get(hf_cfg, "text_config", "num_nextn_predict_layers", None)
  if mtp is None:
    mtp = _hf_get(hf_cfg, "text_config", "mtp_num_hidden_layers", None)
  audio = _hf_get(hf_cfg, "audio_config", "encoder_layers", None)
  return (
      int(v_depth) if v_depth is not None else None,
      int(mtp) if mtp is not None else None,
      int(audio) if audio is not None else None,
  )


@dataclasses.dataclass(frozen=True)
class ModelSpec:
  """Frozen architecture, shape, quantization, and inactive-tower metadata for family rules."""

  model_name: str
  decoder_block: str
  num_decoder_layers: int
  emb_dim: int
  num_query_heads: int
  num_kv_heads: int
  head_dim: int
  mlp_dim: int
  moe_mlp_dim: int
  vocab_size: int
  num_experts: int = 1
  shared_experts: int = 0
  tie_word_embeddings: bool = False
  inhomogeneous_layer_cycle_interval: int = 1
  weight_dtype: np.dtype[Any] = dataclasses.field(default_factory=lambda: np.dtype(np.float32))
  weight_block_size: int | None = None
  hf_prefix: str = "model"
  hf_vocab_size: int | None = None
  hf_expert_axis_grouped: bool | None = None
  hf_disk_fused_gate_up: bool = False
  gdn_num_key_heads: int = 0
  gdn_num_value_heads: int = 0
  gdn_key_head_dim: int = 0
  gdn_value_head_dim: int = 0
  gdn_conv_kernel_dim: int = 0
  use_multimodal: bool = False
  vision_num_layers: int = 0
  vision_hidden_size: int = 0
  vision_num_heads: int = 0
  hf_vision_layers: int | None = None
  hf_mtp_num_layers: int | None = None
  hf_audio_layers: int | None = None

  def __post_init__(self) -> None:
    if not isinstance(self.hf_prefix, str) or not self.hf_prefix:
      raise PlanError("invalid_rule", [f"hf_prefix must be a non-empty str, got {self.hf_prefix!r}"])
    if self.weight_block_size is not None and (
        isinstance(self.weight_block_size, bool)
        or not isinstance(self.weight_block_size, int)
        or self.weight_block_size <= 0
    ):
      raise PlanError("invalid_rule", [f"weight_block_size must be a positive int, got {self.weight_block_size!r}"])
    if self.hf_vocab_size is not None:
      if (
          isinstance(self.hf_vocab_size, bool)
          or not isinstance(self.hf_vocab_size, int)
          or not (0 < self.hf_vocab_size <= self.vocab_size)
      ):
        raise PlanError(
            "invalid_rule",
            [f"hf_vocab_size must be in (0, vocab_size={self.vocab_size}], got {self.hf_vocab_size!r}"],
        )
    _validate_fp8_block_dims(self)

  @classmethod
  def from_maxtext_config(cls, cfg: Any) -> ModelSpec:
    """Builds a `ModelSpec` from a MaxText config with zero `transformers` dependency."""
    return cls.from_configs(cfg, hf_cfg=None)

  @classmethod
  def from_configs(cls, cfg: Any, hf_cfg: Any = None) -> ModelSpec:
    """Builds a `ModelSpec` from a MaxText config and optional HF config (MaxText dims take precedence)."""
    raw_block = getattr(cfg, "decoder_block", "")
    decoder_block = str(getattr(raw_block, "value", raw_block))
    weight_dtype = _normalize_weight_dtype(getattr(cfg, "weight_dtype", "float32"))
    block_size = _normalize_block_size(getattr(cfg, "weight_block_size", None))
    num_experts = _cfg_int(cfg, "num_experts", default=1)
    fp8 = ops.np_dtype("float8_e4m3fn")

    is_qwen35_non_fp8_moe = decoder_block == "qwen3_5" and num_experts > 1 and weight_dtype != fp8
    hf_eag: bool | None = None if num_experts <= 1 else is_qwen35_non_fp8_moe
    override_eag = _hf_get(hf_cfg, None, "hf_expert_axis_grouped", None)
    if override_eag is not None:
      hf_eag = bool(override_eag)

    hf_disk_fused = is_qwen35_non_fp8_moe
    override_fused = _hf_get(hf_cfg, None, "hf_disk_fused_gate_up", None)
    if override_fused is not None:
      hf_disk_fused = bool(override_fused)

    hf_prefix = "model.language_model" if decoder_block == "qwen3_5" else "model"
    hf_vocab_size = _hf_get(hf_cfg, "text_config", "vocab_size", None)

    gdn_cfg = cfg if decoder_block in ("qwen3_5", "qwen3_next") else None
    use_mm = bool(getattr(cfg, "use_multimodal", False))
    mm_cfg = cfg if use_mm else None
    emb_dim = _cfg_int(cfg, "emb_dim", "base_emb_dim")
    mlp_dim = _cfg_int(cfg, "mlp_dim", "base_mlp_dim")
    raw_moe_mlp_dim = _cfg_int(cfg, "moe_mlp_dim", "base_moe_mlp_dim", default=mlp_dim)
    moe_mlp_dim = raw_moe_mlp_dim if raw_moe_mlp_dim > 0 else mlp_dim
    hf_vision_layers, hf_mtp_num_layers, hf_audio_layers = _extract_hf_inactive_depths(hf_cfg)

    return cls(
        model_name=str(getattr(cfg, "model_name", "")),
        decoder_block=decoder_block,
        num_decoder_layers=_cfg_int(cfg, "num_decoder_layers", "base_num_decoder_layers"),
        emb_dim=emb_dim,
        num_query_heads=_cfg_int(cfg, "num_query_heads", "base_num_query_heads"),
        num_kv_heads=_cfg_int(cfg, "num_kv_heads", "base_num_kv_heads"),
        head_dim=_cfg_int(cfg, "head_dim"),
        mlp_dim=mlp_dim,
        moe_mlp_dim=moe_mlp_dim,
        vocab_size=_cfg_int(cfg, "vocab_size"),
        num_experts=num_experts,
        shared_experts=_cfg_int(cfg, "shared_experts", default=0),
        tie_word_embeddings=bool(getattr(cfg, "logits_via_embedding", False)),
        inhomogeneous_layer_cycle_interval=_cfg_int(cfg, "inhomogeneous_layer_cycle_interval", default=1),
        weight_dtype=weight_dtype,
        weight_block_size=block_size,
        hf_prefix=hf_prefix,
        hf_vocab_size=hf_vocab_size,
        hf_expert_axis_grouped=hf_eag,
        hf_disk_fused_gate_up=hf_disk_fused,
        gdn_num_key_heads=_cfg_int(gdn_cfg, "gdn_num_key_heads", default=0),
        gdn_num_value_heads=_cfg_int(gdn_cfg, "gdn_num_value_heads", default=0),
        gdn_key_head_dim=_cfg_int(gdn_cfg, "gdn_key_head_dim", default=0),
        gdn_value_head_dim=_cfg_int(gdn_cfg, "gdn_value_head_dim", default=0),
        gdn_conv_kernel_dim=_cfg_int(gdn_cfg, "gdn_conv_kernel_dim", default=0),
        use_multimodal=use_mm,
        vision_num_layers=_cfg_int(mm_cfg, "num_hidden_layers_for_vit"),
        vision_hidden_size=_cfg_int(mm_cfg, "hidden_size_for_vit"),
        vision_num_heads=_cfg_int(mm_cfg, "num_attention_heads_for_vit"),
        hf_vision_layers=hf_vision_layers,
        hf_mtp_num_layers=hf_mtp_num_layers,
        hf_audio_layers=hf_audio_layers,
    )


def _invert_layout_rules(layout_rules: Sequence[LayoutRule]) -> list[dict[str, Any]]:
  """Inverts canonical->stored LayoutRules into stored->canonical wire rule dicts."""
  return [
      {
          "source_keys": list(r.target_keys),
          "target_keys": list(r.source_keys),
          "ops": ops.invert(r.ops),
      }
      for r in reversed(layout_rules)
  ]


def _lower_forward_rule(rule: WeightRenaming | WeightConverter) -> dict[str, Any] | None:
  if isinstance(rule, WeightRenaming):
    return {"source_keys": [rule.maxtext], "target_keys": [rule.hf], "ops": []}
  flat_ops = [op for step in rule.steps for op in step.to_hf]
  if any(next(iter(op)) in _OMITTED_SRC_RULE_OPS for op in flat_ops):
    return None
  return {"source_keys": list(rule.maxtext), "target_keys": list(rule.hf), "ops": flat_ops}


def _append_hf_ties(fwd_rules: list[dict[str, Any]], hf_ties: Sequence[Tie]) -> None:
  producer_by_hf = {r["target_keys"][0]: r for r in fwd_rules if len(r["target_keys"]) == 1}
  for tie in hf_ties:
    prod = producer_by_hf.get(tie.same_as)
    if prod is None:
      raise PlanError("invalid_rule", [f"Tie(HF, {tie.name!r}, {tie.same_as!r}) references unknown target"])
    fwd_rules.append({"source_keys": list(prod["source_keys"]), "target_keys": [tie.name], "ops": list(prod["ops"])})


def _should_drop_rule(r: Drop | Tie, present_mt: set[str]) -> bool:
  if r.side is not Names.MAXTEXT:
    return False
  if isinstance(r, Tie):
    return r.name in present_mt
  return not r.optional or r.name in present_mt


def _is_optional_absent(rule: WeightRenaming | WeightConverter, present_mt: set[str], produced_tmp: set[str]) -> bool:
  if not rule.optional:
    return False
  keys = (rule.maxtext,) if isinstance(rule, WeightRenaming) else rule.maxtext
  return any(k not in (produced_tmp if k.startswith(ops.TMP_KEY_PREFIX) else present_mt) for k in keys)


def _extract_family_forward(rules: Sequence[Rule], present_mt: set[str]) -> tuple[list[dict[str, Any]], list[str]]:
  """Lowers family rules into forward MAXTEXT->HF rule dicts and MaxText dropped_keys."""
  fwd_rules: list[dict[str, Any]] = []
  produced_tmp: set[str] = set()
  dropped: list[str] = []
  hf_ties: list[Tie] = []
  for r in rules:
    if isinstance(r, (WeightRenaming, WeightConverter)):
      if _is_optional_absent(r, present_mt, produced_tmp) or (lowered := _lower_forward_rule(r)) is None:
        continue
      fwd_rules.append(lowered)
      produced_tmp.update(k for k in lowered["target_keys"] if k.startswith(ops.TMP_KEY_PREFIX))
    elif isinstance(r, (Drop, Tie)) and _should_drop_rule(r, present_mt):
      dropped.append(r.name)
    elif isinstance(r, Tie) and r.side is Names.HF:
      hf_ties.append(r)

  _append_hf_ties(fwd_rules, hf_ties)
  return fwd_rules, dropped


def _is_fusible_family_rule(f_rule: Mapping[str, Any]) -> bool:
  if len(f_rule["source_keys"]) != 1 or len(f_rule["target_keys"]) != 1:
    return False
  if f_rule["target_keys"][0].startswith(ops.TMP_KEY_PREFIX):
    return False
  return not any("unstack" in op or "stack" in op for op in f_rule["ops"])


def _can_fuse_single_hop(
    s_rule: Mapping[str, Any],
    family_by_src: Mapping[str, list[int]],
    fwd_rules: Sequence[Mapping[str, Any]],
    dropped_set: set[str],
) -> list[int] | None:
  """Returns indices of L identical 1->1 family rules fusible into a 1-axis unstack, or None."""
  srcs, tgts, s_ops = s_rule["source_keys"], s_rule["target_keys"], s_rule["ops"]
  if (
      len(srcs) != 1
      or not tgts
      or len(s_ops) != 1
      or "unstack" not in s_ops[0]
      or srcs[0].startswith(ops.TMP_KEY_PREFIX)
      or any(k.startswith(ops.TMP_KEY_PREFIX) or k in dropped_set for k in tgts)
  ):
    return None
  indices = [matches[0] for tgt in tgts if len(matches := family_by_src.get(tgt, ())) == 1]
  if len(indices) != len(tgts) or not all(_is_fusible_family_rule(fwd_rules[i]) for i in indices):
    return None
  first_ops = fwd_rules[indices[0]]["ops"]
  return None if any(fwd_rules[i]["ops"] != first_ops for i in indices[1:]) else indices


def _emit_src_rule_entry(
    s_rule: dict[str, Any],
    family_by_src: Mapping[str, list[int]],
    fwd_rules: Sequence[dict[str, Any]],
    dropped_set: set[str],
    consumed_family: set[int],
    remap_to_tmp: dict[str, str],
    *,
    allow_extensions: bool,
) -> list[dict[str, Any]]:
  """Emits manifest rules for one inverted source rule: kept, fused with family rules, or tmp-chained."""
  tgts = s_rule["target_keys"]
  if all(t.startswith(ops.TMP_KEY_PREFIX) for t in tgts):
    return [s_rule]
  dropped_tgts = [t for t in tgts if t in dropped_set]
  if dropped_tgts and len(dropped_tgts) < len(tgts) and not allow_extensions:
    raise PlanError("invalid_rule", [f"Partial-rule dropped_keys {dropped_tgts!r} require allow_extensions=True"])
  if dropped_tgts and len(dropped_tgts) == len(tgts):
    return [s_rule]
  fused_idxs = _can_fuse_single_hop(s_rule, family_by_src, fwd_rules, dropped_set)
  if fused_idxs is not None:
    consumed_family.update(fused_idxs)
    first_ops = fwd_rules[fused_idxs[0]]["ops"]
    return [
        {
            "source_keys": list(s_rule["source_keys"]),
            "target_keys": [fwd_rules[i]["target_keys"][0] for i in fused_idxs],
            "ops": ops.simplify([*s_rule["ops"], *first_ops]),
        }
    ]
  if not any(t in family_by_src for t in tgts):
    return [s_rule]
  tmp_tgts = [f"{ops.TMP_KEY_PREFIX}canon:{t}" for t in tgts]
  for real_t, tmp_t in zip(tgts, tmp_tgts, strict=True):
    remap_to_tmp[real_t] = tmp_t
  out = [{"source_keys": list(s_rule["source_keys"]), "target_keys": tmp_tgts, "ops": list(s_rule["ops"])}]
  # Emit pass-throughs for dropped or unmapped targets so no __tmp__:* key dangles or fans out.
  out.extend({"source_keys": [remap_to_tmp[t]], "target_keys": [t], "ops": []} for t in tgts if t not in family_by_src)
  return out


def _compose_src_and_family(
    src_inv: list[dict[str, Any]],
    fwd_rules: list[dict[str, Any]],
    dropped: list[str],
    *,
    allow_extensions: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
  """Composes inverted source layout rules with forward family rules into Showcase-3 manifest rules."""
  dropped_set = set(dropped)
  family_by_src: dict[str, list[int]] = {}
  for idx, r in enumerate(fwd_rules):
    for key in r["source_keys"]:
      family_by_src.setdefault(key, []).append(idx)

  emitted: list[dict[str, Any]] = []
  consumed_family: set[int] = set()
  remap_to_tmp: dict[str, str] = {}
  for s_rule in src_inv:
    emitted.extend(
        _emit_src_rule_entry(
            s_rule,
            family_by_src,
            fwd_rules,
            dropped_set,
            consumed_family,
            remap_to_tmp,
            allow_extensions=allow_extensions,
        )
    )
  for idx, f_rule in enumerate(fwd_rules):
    if idx not in consumed_family:
      emitted.append(
          {
              "source_keys": [remap_to_tmp.get(k, k) for k in f_rule["source_keys"]],
              "target_keys": list(f_rule["target_keys"]),
              "ops": list(f_rule["ops"]),
          }
      )
  return emitted, list(dict.fromkeys(dropped))


def shape_after_ops(shape: tuple[int, ...], edge_ops: Sequence[ops.Op]) -> tuple[int, ...] | None:
  """Propagates `shape` through `unstack`/`transpose`; None when any other shape-changing op makes it unknown."""
  dims = list(shape)
  for op in edge_ops:
    if "unstack" in op:
      del dims[int(op["unstack"]["axis"]) % len(dims)]
    elif "transpose" in op:
      dims = [dims[a] for a in op["transpose"]["axes"]]
    elif not _SHAPE_NEUTRAL_OPS.intersection(op):
      return None
  return tuple(dims)


def _canonical_shapes(src: Layout, src_inv: Sequence[Mapping[str, Any]]) -> dict[str, tuple[int, ...]]:
  """Computes canonical shapes from `src.leaves` and inverted `src.rules`, omitting keys whose shape is unknown."""
  shapes: dict[str, tuple[int, ...]] = {k: v.shape for k, v in (src.leaves or {}).items()}
  for r in src_inv:
    if len(r["source_keys"]) != 1 or r["source_keys"][0] not in shapes:
      continue
    out_shape = shape_after_ops(shapes[r["source_keys"][0]], r["ops"])
    if out_shape is not None:
      shapes.update(dict.fromkeys(r["target_keys"], out_shape))
  return shapes


def _expand_2d_experts(fwd_rules: list[dict[str, Any]], canon_shapes: Mapping[str, tuple[int, ...]]) -> None:
  """Expands canonical 3D `.experts.<proj>` rules into 2D `.experts.<e>.<proj>` via `unstack(0)`."""
  for r in fwd_rules:
    if (
        len(r["target_keys"]) != 1
        or r["target_keys"][0].startswith(ops.TMP_KEY_PREFIX)
        or ".experts." not in r["target_keys"][0]
    ):
      continue
    prefix, rest = r["target_keys"][0].split(".experts.", 1)
    if rest.split(".", 1)[0].isdigit():
      continue
    src_key = r["source_keys"][0]
    shape = canon_shapes.get(src_key)
    if shape is None or not shape or shape[0] <= 0:
      raise PlanError("invalid_rule", [f"expert_axis_grouped=False requires concrete expert dim for {src_key!r}"])
    r["target_keys"] = [f"{prefix}.experts.{e}.{rest}" for e in range(shape[0])]
    r["ops"] = [*r["ops"], {"unstack": {"axis": 0}}]


def src_rule(
    rules: Sequence[Rule],
    src: Layout,
    *,
    allow_extensions: bool = True,
    expert_axis_grouped: bool = True,
) -> dict[str, Any]:
  """Compiles family rules and a source `Layout` into a validated Protocol `weight_mapping` JSON dict."""
  if src.names is not Names.MAXTEXT:
    raise PlanError("invalid_rule", [f"src_rule requires Names.MAXTEXT source layout, got {src.names}"])
  src_inv = _invert_layout_rules(src.rules)
  canonical_from_src = {t for r in src_inv for t in r["target_keys"] if not t.startswith(ops.TMP_KEY_PREFIX)}
  src_leaf_keys = set(src.leaves) if src.leaves is not None else set()
  present_mt = src_leaf_keys | canonical_from_src

  fwd_rules, dropped = _extract_family_forward(rules, present_mt)
  if src.expert_axis_grouped is True and not expert_axis_grouped:
    _expand_2d_experts(fwd_rules, _canonical_shapes(src, src_inv))
  emitted_rules, emitted_dropped = _compose_src_and_family(src_inv, fwd_rules, dropped, allow_extensions=allow_extensions)
  if not allow_extensions:
    bad_exts = sorted({name for r in emitted_rules for op in r["ops"] if (name := next(iter(op))) not in _CORE_OP_NAMES})
    if bad_exts:
      raise PlanError("invalid_rule", [f"Extension op(s) {bad_exts!r} require allow_extensions=True"])
  manifest: dict[str, Any] = {
      "schema_version": ops.SCHEMA_VERSION,
      "rules": emitted_rules,
      "tied_keys": [],
      "dropped_keys": emitted_dropped,
  }
  if src.expert_axis_grouped is True:
    manifest["expert_axis_grouped"] = bool(expert_axis_grouped)
  return ops.validate_manifest(manifest)
