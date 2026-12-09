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

"""Typed bidirectional weight-conversion rules, ModelSpec, and Family."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal, TypeAlias

import numpy as np

from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import LayoutRule, Names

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
]

Tower: TypeAlias = Literal["language", "vision", "audio", "mtp"]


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
