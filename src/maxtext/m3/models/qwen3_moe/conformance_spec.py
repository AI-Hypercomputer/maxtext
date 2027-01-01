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

"""Conformance spec for Qwen3-MoE (`m3/README.md` Invariants (1)-(7))."""

from collections.abc import Mapping

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.qwen3_moe import modeling_qwen3_moe
from maxtext.m3.models.qwen3_moe import qwen3_moe_config
from tests.unit.m3.conformance import spec
from tests.unit.m3.conformance import transforms
from tests.utils import m3_test_utils

_BATCH_SIZE = 4
_SEQ_LEN = 8
_BF16_ATOL = 5e-2
_BF16_RTOL = 5e-2

# Every sharded dimension is even and `num_experts=8` divides `expert=2`, so the 2x2 driver mesh and the
# `(fsdp=2, expert=2)` EP mesh divide all of them.
_QWEN3_MOE_MINI_CFG = m3_test_utils.tiny_model_config(
    "qwen3-30b-a3b",
    logits_dot_in_fp32=True,
    cast_logits_to_fp32=True,
    compute_dtype=DType.FLOAT32,
    param_dtype=DType.FLOAT32,
    param_scan_axis=0,
)
assert isinstance(_QWEN3_MOE_MINI_CFG, qwen3_moe_config.Qwen3MoeConfig)
_VOCAB_SIZE = _QWEN3_MOE_MINI_CFG.vocab_size
_NUM_LAYERS = _QWEN3_MOE_MINI_CFG.num_hidden_layers

_QWEN3_MOE_MINI_BF16_CFG = _QWEN3_MOE_MINI_CFG.model_copy(
    update={
        "compute_dtype": DType.BFLOAT16,
        "logits_dot_in_fp32": False,
    },
)

_QWEN3_MOE_FULL_SCALE_CFG = qwen3_moe_config.Qwen3MoeConfig.qwen3_30b_a3b().model_copy(
    update={"param_scan_axis": 0},
)


def _build_qwen3_moe_with_cfg(
    cfg: qwen3_moe_config.Qwen3MoeConfig,
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `Qwen3MoeModel` with `cfg` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  if not isinstance(scan_layers, bool):
    raise TypeError(f"scan_layers must be bool, got {type(scan_layers).__name__}.")
  if remat_policy not in ("none", "full"):
    raise ValueError(f"remat_policy must be 'none' or 'full', got {remat_policy!r}.")
  with jax.sharding.set_mesh(mesh):
    # `moe=None` resolves to `cfg.default_moe_kernel()` (`gmm_v2`), the sharded EP/TP executor.
    model = m3_sharding.end_eager_placement(modeling_qwen3_moe.Qwen3MoeModel(cfg, mesh, rngs=rngs))
    return transforms.apply_scan_and_remat(
        model,
        scan_layers=scan_layers,
        param_scan_axis=cfg.param_scan_axis,
        remat_policy=remat_policy,
    )


def _build_qwen3_moe_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `fp32` `Qwen3MoeModel` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  return _build_qwen3_moe_with_cfg(_QWEN3_MOE_MINI_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_qwen3_moe_bf16_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `bfloat16` `Qwen3MoeModel` on `mesh` for Check 9a."""
  return _build_qwen3_moe_with_cfg(_QWEN3_MOE_MINI_BF16_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_qwen3_moe_full_scale_abstract_model(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Evaluates abstract shapes and `PartitionSpec`s for full-scale `qwen3-30b-a3b` (0 HBM)."""
  proj_sharding = transforms.ProjectedSharding(transforms.four_axis_abstract_mesh(mesh))

  def _construct() -> nnx.Module:
    model = modeling_qwen3_moe.Qwen3MoeModel(_QWEN3_MOE_FULL_SCALE_CFG, None, sharding=proj_sharding, rngs=nnx.Rngs(0))
    return transforms.apply_scan_and_remat(
        model,
        scan_layers=scan_layers,
        param_scan_axis=_QWEN3_MOE_FULL_SCALE_CFG.param_scan_axis,
        remat_policy=remat_policy,
    )

  with m3_sharding.allow_unsharded_construction():
    return nnx.eval_shape(_construct)


def _build_qwen3_moe_batch(
    key: jax.Array,
    mesh: jax.sharding.Mesh,
) -> Mapping[str, jax.Array]:
  """Builds batch-sharded `(4, 8)` token, position, and segment IDs."""
  input_ids = jax.random.randint(key, (_BATCH_SIZE, _SEQ_LEN), 1, _VOCAB_SIZE, dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(_SEQ_LEN, dtype=jnp.int32), (_BATCH_SIZE, _SEQ_LEN))
  segment_ids = jnp.ones((_BATCH_SIZE, _SEQ_LEN), dtype=jnp.int32)
  batch_spec = m3_sharding.DefaultSharding()("batch_tokens", ("batch", None), m3_sharding.TensorType.ACTIVATION)
  batch_sharding = jax.sharding.NamedSharding(mesh, m3_sharding.project_spec_to_mesh(batch_spec, mesh))
  return {
      "input_ids": jax.device_put(input_ids, batch_sharding),
      "positions": jax.device_put(positions, batch_sharding),
      "segment_ids": jax.device_put(segment_ids, batch_sharding),
  }


def _forward_qwen3_moe(
    model: nnx.Module,
    batch: Mapping[str, jax.Array],
) -> spec.ForwardOutput:
  """Executes `Qwen3MoeModel` forward pass (`m3/README.md` Invariants (2), (7))."""
  if not isinstance(model, modeling_qwen3_moe.Qwen3MoeModel):
    raise TypeError(f"Expected Qwen3MoeModel, got {type(model).__name__}.")
  out = model(
      batch["input_ids"],
      positions=batch["positions"],
      segment_ids=batch["segment_ids"],
  )
  assert isinstance(out.logits, jax.Array)
  return spec.ForwardOutput(primary=out.logits)


def _loss_qwen3_moe(
    out: spec.ForwardOutput,
    batch: Mapping[str, jax.Array],
    aux_weights: Mapping[str, float],
) -> jax.Array:
  """Computes masked fp32 cross-entropy loss (`m3/README.md` Invariant (4))."""
  del aux_weights
  targets = jnp.roll(batch["input_ids"], shift=-1, axis=-1)
  valid_mask = (batch["segment_ids"] != 0).astype(jnp.float32)
  log_probs = jax.nn.log_softmax(out.primary.astype(jnp.float32), axis=-1)
  token_nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
  return jnp.sum(token_nll * valid_mask) / jnp.maximum(jnp.sum(valid_mask), 1.0)


def make_qwen3_moe_conformance_spec() -> spec.ConformanceSpec:
  """Constructs the `qwen3-30b-a3b` `ConformanceSpec` (`m3/README.md` Invariants (1)-(7))."""
  return spec.ConformanceSpec(
      model_name="qwen3-30b-a3b",
      output_kind=spec.OutputKind.LOGITS,
      build_model=_build_qwen3_moe_model,
      build_batch=_build_qwen3_moe_batch,
      forward_fn=_forward_qwen3_moe,
      loss_fn=_loss_qwen3_moe,
      # `m3.infra.scan` replaces `nnx.Sequential` (`decoder.layers.layers.{0..N}`) with stacked `ScannedLayers`
      # (`decoder.layers.*`), so Check 1 compares path-identical unscanned remat variants. Checks 2-11 run
      # `(scan=True, remat="none")`, Check 12 uses `(scan=True, remat="full")` only for abstract sharding
      # while its VJP residual check runs with `scan=False`, and `(scan=True, remat="none"|"full")` forward/backward
      # plus scanned-gradient parity across `param_scan_axis` are covered in
      # `tests/unit/m3/qwen3_moe_test.py::test_scanned_and_remat_forward_backward_parity`.
      scan_remat_variants=((False, "none"), (False, "full")),
      stacked_param_path_patterns=(r"^decoder\.layers\.",),
      num_scanned_blocks=_NUM_LAYERS,
      expert_weight_param_patterns=(r"\.moe_block\.(wi_0|wi_1|wo)$",),
      build_bf16_model=_build_qwen3_moe_bf16_model,
      bf16_atol=_BF16_ATOL,
      bf16_rtol=_BF16_RTOL,
      build_full_scale_abstract_model=_build_qwen3_moe_full_scale_abstract_model,
      skips={
          spec.CheckId.AUX_LOSS_GRAD_COUPLING: spec.SkipDeclaration(
              spec.SkipStatus.NOT_APPLICABLE,
              "Qwen3MoeModel rejects router_aux_loss_coef > 0 (modeling_qwen3_moe.py); the router load-balance"
              " auxiliary loss is not implemented yet, so there is no auxiliary loss to couple.",
          ),
          spec.CheckId.PACKING_AND_PADDING_ISOLATION: spec.SkipDeclaration(
              spec.SkipStatus.NOT_APPLICABLE,
              "Qwen3MoeAttention masks segment_ids == 0 in core/kernels.py, but Qwen3MoeModel leaves residual, MoE,"
              " and output logits unmasked at padding positions (same gap as qwen3, b/585591291).",
          ),
      },
  )


spec.register_conformance_spec(make_qwen3_moe_conformance_spec)
