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

"""`MoEConfig`: runtime settings for the shared m3 routed-expert executor (`TrainingConfig.moe`)."""

import math
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Routed-expert kernels `m3/core/moe.py` implements (`MoEExecutor.kind`).
MoEKernel = Literal["gmm_v2", "tokamax", "ragged_dot", "dense"]

_UNSUPPORTED_BOOL_OFF_MOE_FIELDS: tuple[str, ...] = (
    "use_ring_of_experts",
    "use_random_routing",
    "use_te_grouped_gemm",
    "te_moe_block",
    "te_moe_disable_cudnn_gmm_fusion",
    "te_moe_quantize_before_fsdp_all_gather",
    "fp8_moe",
    "fp8_moe_fake_quant",
    "moe_fp8_native_fwd",
    "moe_flat_fsdp_weights",
    "shard_exp_on_fsdp",
    "shard_embed_moe_on_fsdp",
    "use_2d_fsdp_sharding",
    "moe_fsdp_use_two_stage_all_gather",
    "moe_wo_fsdp_on_mlp",
    "moe_transpose_wo_drhs",
    "moe_use_fused_gmm3d",
    "moe_dispatch_no_expert_sharding",
    "moe_use_megatron_seq_aux_loss",
    "moe_exclude_padding_from_routing",
    "float32_gate_logits",
    "merge_gating_gmm",
    "moe_pin_sparse_core_all_gathers",
    "moe_pin_sparse_core_ep_all_gathers",
    "moe_pin_sparse_core_fsdp_all_gathers",
    "moe_pin_sparse_core_fsdp_all_gathers_fwd_only",
    "moe_quantize_token_all_gather",
    "moe_quantize_a2a_pack_scales",
    "moe_accumulate_chunk_wgrad",
    "moe_accumulate_wi_dlhs",
    "moe_gmm_v2_dlhs_transpose_rhs",
    "moe_gmm_v2_tail_chunks",
    "moe_bwd_prequant_before_unsort",
    "moe_combine_bwd_direct_qarray",
    "moe_3d_dlhs_partial_sum",
    "moe_chunk_barrier",
    "moe_log_max_load_ratio",
    "log_required_ragged_buffer_factor",
    "router_topk_matmul_vjp",
    "moe_topk_before_ep_all_gather",
    "moe_tc_ragged_sort",
    "moe_tc_ragged_weights_on_activation",
    "moe_tc_ragged_3d_dispatch",
    "moe_tc_window_routing",
    "moe_use_direct_token_gather",
    "moe_packed_routing_sort",
    "moe_tc_routing_offload_free",
    "moe_unsliced_prefused_wi",
    "prefuse_moe_weights",
    "moe_tc_combine",
    "moe_tc_permute",
    "use_gather_mosaic_kernel",
    "ragged_sort_use_single_sparsecore",
    "ragged_unsort_spread_masked_indices",
    "ragged_gather_fallback",
    "ragged_gather_reduce_fallback",
    "use_gmm_v2_heuristic_tiling",
    "defer_small_all_reduces",
    "use_batch_split_schedule",
    "use_manual_quantization",
    "moe_fused_gmm3d_prequant_dy",
    "moe_fused_gmm3d_early_dwo_rs",
    "moe_fused_gmm3d_sc_routed_gather",
    "moe_fused_gmm3d_exact_topk_combine",
    "moe_fused_gmm3d_exact_topk_out_2d",
    "moe_fused_gmm3d_inv_perm_combine",
    "moe_fused_gmm3d_relayout_x_2d_to_3d",
    "moe_fused_gmm3d_fused_quant_relayout",
    "moe_fused_gmm3d_overlap_dcoeffs_scatter",
)

_UNSUPPORTED_BOOL_ON_MOE_FIELDS: tuple[str, ...] = (
    "float32_weight_sum",
    "use_custom_sort_vjp",
    "moe_fp8_native_fwd_lhs_f32_scale",
    "moe_tc_ragged_mask_padding",
    "moe_fused_gmm3d_gmm_combine",
    "moe_fused_gmm3d_split_gate_bwd",
    "moe_fused_gmm3d_split_dw_gate",
)

_UNSUPPORTED_OPTIONAL_STR_MOE_FIELDS: tuple[str, ...] = (
    "te_gmm_quantization",
    "moe_quantize_combine_bwd_method",
    "moe_quantize_dispatch_fwd_method",
    "moe_quantize_combine_fwd_method",
    "moe_quantize_dispatch_bwd_method",
    "moe_dropless_fallback",
)

_UNSUPPORTED_ENUM_STR_MOE_FIELDS: dict[str, str] = {
    "moe_weight_quantization_granularity": "per_channel",
    "moe_routing_index_math": "sort",
    "moe_quant_dtype": "bf16",
    "moe_fake_quant_dtype": "bf16",
    "moe_fp8_fake_quant_hoist": "off",
    "moe_fp8_native_fwd_acc_dtype": "float32",
    "moe_gmm_fusion_mode": "none",
}

_UNSUPPORTED_FLOAT_MOE_FIELDS: dict[str, float] = {
    "eval_ragged_buffer_factor": -1.0,
    "first_phase_ragged_buffer_factor": 0.0,
}

_UNSUPPORTED_INT_MOE_FIELDS: dict[str, int] = {
    "te_ep_overflow_check_every_n_steps": 20,
    "num_moe_token_chunks": 1,
    "retry_num_moe_token_chunks": 2,
    "num_moe_emb_chunks": 0,
    "moe_fp8_native_fwd_lhs_block_size": 0,
    "expert_replicas_per_device": 0,
    "expert_replica_max_send": 4,
    "retry_dropless_first_steps": 0,
    "batch_split_factor": 1,
    "moe_wi_ag_latency_ns": 0,
    "moe_fsdp_all_gather_sparse_core_id": 0,
    "moe_ep_all_gather_sparse_core_id": 1,
    "moe_tc_ragged_gather_block_size": 1024,
    "moe_tc_ragged_reduce_block_size": 896,
    "moe_tc_combine_block_tokens": 256,
    "moe_tc_combine_expert_chunks": 1,
    "moe_tc_combine_col_chunks": 1,
    "moe_tc_permute_block_tokens": 512,
    "moe_tc_permute_expert_chunks": 1,
    "moe_tc_permute_col_chunks": 1,
    "moe_fused_gmm3d_gate_tile_m": 768,
    "moe_fused_gmm3d_gate_tile_k": 1024,
    "moe_fused_gmm3d_dgrad_tile_rows": 256,
    "moe_fused_gmm3d_dgrad_bucket_rows": 128,
    "moe_fused_gmm3d_dgrad_tile_n": 512,
    "moe_fused_gmm3d_dx_tile_m": 512,
    "moe_fused_gmm3d_dx_tile_k": 3072,
    "moe_fused_gmm3d_dx_tile_n": 2048,
    "moe_fused_gmm3d_dw_tile_k": 1024,
    "moe_fused_gmm3d_dgrad_tile_k": 1024,
    "moe_fused_gmm3d_wgrad_schedule_mode": 0,
    "ragged_gather_cost_estimate_flops": -1,
    "ragged_gather_reduce_cost_estimate_flops": -1,
    "ragged_gather_cost_estimate_bytes_accessed": -1,
    "ragged_gather_reduce_cost_estimate_bytes_accessed": -1,
    "wi_tile_fwd_batch_seq": 512,
    "wi_tile_fwd_embed_dim": 1024,
    "wi_tile_fwd_mlp_dim": 1024,
    "wi_tile_fwd_rhs_buffer_count": 0,
    "eval_wi_tile_fwd_batch_seq": 512,
    "eval_wi_tile_fwd_embed_dim": 1024,
    "eval_wi_tile_fwd_mlp_dim": 1024,
    "wi_tile_dlhs_batch_seq": 512,
    "wi_tile_dlhs_embed_dim": 1024,
    "wi_tile_dlhs_mlp_dim": 1024,
    "wi_tile_drhs_batch_seq": 512,
    "wi_tile_drhs_embed_dim": 1024,
    "wi_tile_drhs_mlp_dim": 1024,
    "wo_tile_fwd_batch_seq": 512,
    "wo_tile_fwd_embed_dim": 1024,
    "wo_tile_fwd_mlp_dim": 1024,
    "eval_wo_tile_fwd_batch_seq": 512,
    "eval_wo_tile_fwd_embed_dim": 1024,
    "eval_wo_tile_fwd_mlp_dim": 1024,
    "wo_tile_dlhs_batch_seq": 512,
    "wo_tile_dlhs_embed_dim": 1024,
    "wo_tile_dlhs_mlp_dim": 1024,
    "wo_tile_drhs_batch_seq": 512,
    "wo_tile_drhs_embed_dim": 1024,
    "wo_tile_drhs_mlp_dim": 1024,
}

# Every legacy `MaxTextConfig` MoE knob audited by `unsupported_moe_settings`.
UNSUPPORTED_MOE_FIELDS: frozenset[str] = frozenset(
    {
        *_UNSUPPORTED_BOOL_OFF_MOE_FIELDS,
        *_UNSUPPORTED_BOOL_ON_MOE_FIELDS,
        *_UNSUPPORTED_OPTIONAL_STR_MOE_FIELDS,
        *_UNSUPPORTED_ENUM_STR_MOE_FIELDS,
        *_UNSUPPORTED_FLOAT_MOE_FIELDS,
        *_UNSUPPORTED_INT_MOE_FIELDS,
    }
)


def unsupported_moe_settings(config: Any) -> dict[str, Any]:
  """Returns legacy MoE knobs set to non-default values on `config` that m3 does not implement."""
  unsupported: dict[str, Any] = {}
  for field in _UNSUPPORTED_BOOL_OFF_MOE_FIELDS:
    if bool(getattr(config, field, False)):
      unsupported[field] = getattr(config, field)
  for field in _UNSUPPORTED_BOOL_ON_MOE_FIELDS:
    val = getattr(config, field, True)
    if val is not None and not bool(val):
      unsupported[field] = val
  for field in _UNSUPPORTED_OPTIONAL_STR_MOE_FIELDS:
    val = getattr(config, field, None)
    if val is not None and (not isinstance(val, str) or val.strip().lower() not in ("", "none")):
      unsupported[field] = val
  for field, default_str in _UNSUPPORTED_ENUM_STR_MOE_FIELDS.items():
    val = getattr(config, field, default_str)
    if val is not None and (not isinstance(val, str) or val.strip().lower() != default_str):
      unsupported[field] = val
  for field, default_flt in _UNSUPPORTED_FLOAT_MOE_FIELDS.items():
    val = getattr(config, field, default_flt)
    if val is not None and (isinstance(val, bool) or float(val) != default_flt):
      unsupported[field] = val
  for field, default_int in _UNSUPPORTED_INT_MOE_FIELDS.items():
    val = getattr(config, field, default_int)
    if val is not None and (isinstance(val, bool) or val != default_int):
      unsupported[field] = val
  return unsupported


def resolve_moe_kernel(
    *, sparse_matmul: bool, megablox: bool, use_tokamax_gmm: bool, use_gmm_v2: bool
) -> MoEKernel | None:
  """Maps the four legacy `base.yml` kernel booleans to an `MoEConfig.kernel`, with legacy precedence.

  `sparse_matmul=False` is `dense`; `use_tokamax_gmm=True` is `gmm_v2` with `use_gmm_v2=True`, else `tokamax`;
  otherwise `megablox=False` is `ragged_dot`. `megablox=True` alone selects the legacy Megablox kernel, which m3 does
  not implement, so it returns None.
  """
  if use_gmm_v2 and not use_tokamax_gmm:
    raise ValueError("use_gmm_v2=True requires use_tokamax_gmm=True.")
  if not sparse_matmul:
    return "dense"
  if use_tokamax_gmm:
    return "gmm_v2" if use_gmm_v2 else "tokamax"
  return None if megablox else "ragged_dot"


def kernel_pyconfig_flags(kernel: MoEKernel) -> dict[str, bool]:
  """Returns the legacy `base.yml` kernel booleans that select `kernel` (the inverse of `resolve_moe_kernel`)."""
  if kernel == "dense":
    return {"sparse_matmul": False, "megablox": False, "use_tokamax_gmm": False, "use_gmm_v2": False}
  return {
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": kernel in ("gmm_v2", "tokamax"),
      "use_gmm_v2": kernel == "gmm_v2",
  }


class MoEConfig(BaseModel):
  """Runtime settings for the shared routed-expert executor (`m3/core/moe.py`).

  `None` means "off" for the buffer factors and "use the model family's default" for `kernel`.
  """

  model_config = ConfigDict(extra="forbid", frozen=True)

  # The `base.yml` / `MaxTextConfig` fields `from_pyconfig` reads.
  PYCONFIG_FIELDS: ClassVar[tuple[str, ...]] = (
      "sparse_matmul",
      "megablox",
      "use_tokamax_gmm",
      "use_gmm_v2",
      "capacity_factor",
      "ragged_buffer_factor",
      "moe_dropless_buffer_factor",
      "use_ragged_sort",
      "moe_bwd_wgrad_overlap",
      "moe_ep_allgather_tc",
      "moe_fp8",
      "moe_ep_combine_mode",
      "moe_row_scale_placement",
      "moe_tc_ragged_3d_gmm",
      "moe_tc_ragged_flatten_block_size",
      "moe_fused_bwd_quant",
  )

  kernel: MoEKernel | None = Field(
      None,
      description=(
          "Routed-expert kernel: `gmm_v2` (MaxText Pallas `pallas_mosaic_tpu_v2_gmm_kernel`, sharded EP/TP), "
          "`tokamax` (`tokamax.ragged_dot`, sharded EP/TP), `ragged_dot` (`jax.lax.ragged_dot`, EP = TP = 1 unless "
          "the family supports sharded `ragged_dot`), or `dense` (debug/test-only einsum, not for production). "
          "None uses the model family's default."
      ),
  )
  capacity_factor: float | None = Field(
      None,
      gt=0.0,
      allow_inf_nan=False,
      description="Expert capacity factor for token dropping. None is dropless.",
  )
  ragged_buffer_factor: float | None = Field(
      None,
      gt=0.0,
      allow_inf_nan=False,
      description="Bounds the ragged routed-activation buffer. None uses the worst-case size.",
  )
  dropless_buffer_factor: float | None = Field(
      None,
      ge=0.0,
      allow_inf_nan=False,
      description=(
          "EP receive-buffer factor for dropless `ragged_all_to_all` dispatch: None picks 2.0 when the expert axis "
          "is >= 8 and unbounded otherwise; 0.0 is unbounded; > 0.0 bounds the buffer and routes overflow in extra "
          "rounds without dropping tokens."
      ),
  )
  use_ragged_sort: bool = Field(False, description="SparseCore ragged sort in the permute path (sharded kernels only).")
  bwd_wgrad_overlap: bool = Field(
      False,
      description="Tie routed-expert dx and dw cotangents in backward so FSDP wgrad reduce-scatter overlaps earlier.",
  )
  ep_allgather_tc: bool = Field(
      False,
      description="Use EP token all_gather + TensorCore ring_ragged_sort_tc + psum_scatter combine.",
  )
  fp8: bool = Field(
      False,
      description="Enable per-token dynamic FP8 QArray dispatch and per-(expert, out_channel) STE weights.",
  )
  ep_combine_mode: Literal["auto", "tensorcore"] = Field(
      "auto",
      description="EP combine/backward-gather placement: 'auto' (SparseCore) or 'tensorcore'.",
  )
  row_scale_placement: Literal["tc", "auto", "sc"] = Field(
      "tc",
      description="1D row-weight/scale placement: 'tc', 'auto', or 'sc' (explicit SparseCore).",
  )
  tc_ragged_3d_gmm: bool = Field(
      False,
      description="Keep sorted buffer in (buffer, emb // 128, 128) 3D layout through TC-ragged GMMs.",
  )
  tc_ragged_flatten_block_size: int = Field(
      0,
      ge=0,
      description="If > 0, relayout (N, D/128, 128) <-> (N, D) with a Pallas kernel of this block size.",
  )
  fused_bwd_quant: bool = Field(
      False,
      description="Fuse Megablox gmm_v2 backward rhs/lhs scaling + float8_e5m2 quantization in Pallas VMEM.",
  )

  @field_validator("capacity_factor", "ragged_buffer_factor", "dropless_buffer_factor", mode="before")
  @classmethod
  def _reject_bool_factors(cls, value: Any) -> Any:
    if isinstance(value, bool):
      raise ValueError("MoE buffer factors must be floats, not bools.")
    return value

  @model_validator(mode="after")
  def _validate_combinations(self) -> "MoEConfig":
    """Validates cross-field MoE configuration invariants."""
    if self.dropless_buffer_factor:
      if self.capacity_factor is not None:
        raise ValueError("capacity_factor and a positive dropless_buffer_factor cannot both be set.")
      if self.ragged_buffer_factor is not None:
        raise ValueError("ragged_buffer_factor and a positive dropless_buffer_factor cannot both be set.")
    if self.use_ragged_sort and self.kernel in ("ragged_dot", "dense"):
      raise ValueError(f"use_ragged_sort=True requires a sharded kernel (gmm_v2 or tokamax); got kernel={self.kernel!r}.")
    if self.bwd_wgrad_overlap and self.kernel == "dense":
      raise ValueError("bwd_wgrad_overlap=True requires a non-dense kernel (sparse_matmul=True).")
    if (self.ep_allgather_tc or self.fp8) and self.kernel is not None and self.kernel != "gmm_v2":
      raise ValueError(
          "ep_allgather_tc / fp8 requires sparse_matmul=True with use_tokamax_gmm=True and "
          f"use_gmm_v2=True; got kernel={self.kernel!r}."
      )
    if self.tc_ragged_3d_gmm and not self.ep_allgather_tc:
      raise ValueError("tc_ragged_3d_gmm=True requires ep_allgather_tc=True in m3 MoE.")
    if self.tc_ragged_flatten_block_size > 0 and not self.ep_allgather_tc:
      raise ValueError("tc_ragged_flatten_block_size > 0 requires ep_allgather_tc=True in m3 MoE.")
    if self.fused_bwd_quant and not self.fp8:
      raise ValueError("fused_bwd_quant=True requires fp8=True in m3 MoE.")
    return self

  @classmethod
  def from_pyconfig(cls, config: Any) -> "MoEConfig":
    """Reads the legacy `base.yml` MoE settings off a `MaxTextConfig` / `HyperParameters` (or a legacy family config).

    `config` must carry the eight core kernel/buffer/sort fields (`sparse_matmul`, `megablox`, `use_tokamax_gmm`,
    `use_gmm_v2`, `capacity_factor`, `ragged_buffer_factor`, `moe_dropless_buffer_factor`, `use_ragged_sort`); optional
    m3 optimization flags default to their inactive values when omitted on partial legacy stubs.

    The four kernel booleans map to `kernel` through `resolve_moe_kernel`; legacy Megablox (None) is refused by the
    callers that must refuse it (the `from_pyconfig` bridge, the `moe_from_config` validation) before calling this.
    The buffer factors' `-1` ("off" / "auto") maps to None.
    """
    kernel = resolve_moe_kernel(
        sparse_matmul=bool(config.sparse_matmul),
        megablox=bool(config.megablox),
        use_tokamax_gmm=bool(config.use_tokamax_gmm),
        use_gmm_v2=bool(config.use_gmm_v2),
    )

    def _factor(val: Any, *, off_below_zero: bool) -> Any:
      if val is None or isinstance(val, bool):
        return val
      fval = float(val)
      if math.isfinite(fval) and ((off_below_zero and fval < 0.0) or fval == -1.0):
        return None
      return fval

    return cls(
        kernel=kernel,
        capacity_factor=_factor(config.capacity_factor, off_below_zero=True),
        ragged_buffer_factor=_factor(config.ragged_buffer_factor, off_below_zero=True),
        dropless_buffer_factor=_factor(config.moe_dropless_buffer_factor, off_below_zero=False),
        use_ragged_sort=bool(config.use_ragged_sort),
        bwd_wgrad_overlap=bool(getattr(config, "moe_bwd_wgrad_overlap", False)),
        ep_allgather_tc=bool(getattr(config, "moe_ep_allgather_tc", False)),
        fp8=bool(getattr(config, "moe_fp8", False)),
        ep_combine_mode=str(getattr(config, "moe_ep_combine_mode", "auto") or "auto"),
        row_scale_placement=str(getattr(config, "moe_row_scale_placement", "tc") or "tc"),
        tc_ragged_3d_gmm=bool(getattr(config, "moe_tc_ragged_3d_gmm", False)),
        tc_ragged_flatten_block_size=int(getattr(config, "moe_tc_ragged_flatten_block_size", 0) or 0),
        fused_bwd_quant=bool(getattr(config, "moe_fused_bwd_quant", False)),
    )
