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

"""Conformance spec for DeepSeek-V3 (`m3/README.md` Invariants (1)-(7))."""

from collections.abc import Mapping

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.deepseek_v3 import deepseek_v3_config
from maxtext.m3.models.deepseek_v3 import modeling_deepseek_v3
from tests.unit.m3.conformance import spec
from tests.unit.m3.conformance import transforms
from tests.utils import m3_test_utils

_BATCH_SIZE = 4
_SEQ_LEN = 8
# Check 9a tolerance. The 5e-2 default is calibrated on 2-layer dense minis; this mini needs 4 bf16 decoder layers
# (below), which accumulate a median per-token logit drift of ~0.04 and a max of 0.17 (0.11-0.30 across batch seeds;
# 2 dense-only layers already reach 0.066), with occasional single-token spikes from bf16-perturbed top-k routing.
# `rtol` does not help because the largest drifts land on small logits.
_BF16_ATOL = 3e-1
_BF16_RTOL = 5e-2
# `m3.infra.scan` stacks the dense prefix and the MoE suffix into two separate runs (`decoder.layers.layers.{0,1}`),
# so the mini model uses 2 dense + 2 MoE layers to give both runs the same leading axis for Checks 7, 8 and 11.
_NUM_SCANNED_BLOCKS = 2

# Every sharded dimension is even and `n_routed_experts=8` divides `expert=2`, so the 2x2 driver mesh and the
# `(fsdp=2, expert=2)` EP mesh divide all of them.
_DEEPSEEK_V3_MINI_CFG = m3_test_utils.tiny_model_config(
    "deepseek3-tiny",
    num_hidden_layers=2 * _NUM_SCANNED_BLOCKS,
    first_k_dense_replace=_NUM_SCANNED_BLOCKS,
    logits_dot_in_fp32=True,
    cast_logits_to_fp32=True,
    compute_dtype=DType.FLOAT32,
    param_dtype=DType.FLOAT32,
    param_scan_axis=0,
)
assert isinstance(_DEEPSEEK_V3_MINI_CFG, deepseek_v3_config.DeepseekV3Config)
_VOCAB_SIZE = _DEEPSEEK_V3_MINI_CFG.vocab_size

# Check 9a keeps the fp32 vocabulary projection (`logits_dot_in_fp32`), so the bf16 model differs only in its
# bf16 decoder-layer compute, as in the `qwen3-0.6b` spec.
_DEEPSEEK_V3_MINI_BF16_CFG = _DEEPSEEK_V3_MINI_CFG.model_copy(update={"compute_dtype": DType.BFLOAT16})

_DEEPSEEK_V3_FULL_SCALE_CFG = deepseek_v3_config.DeepseekV3Config.deepseek3_671b().model_copy(
    update={"param_scan_axis": 0},
)


def _build_deepseek_v3_with_cfg(
    cfg: deepseek_v3_config.DeepseekV3Config,
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `DeepSeekV3Model` with `cfg` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  if not isinstance(scan_layers, bool):
    raise TypeError(f"scan_layers must be bool, got {type(scan_layers).__name__}.")
  if remat_policy not in ("none", "full"):
    raise ValueError(f"remat_policy must be 'none' or 'full', got {remat_policy!r}.")
  with jax.sharding.set_mesh(mesh):
    # `moe=None` resolves to `cfg.default_moe_kernel()` (`gmm_v2`), the sharded EP/TP executor.
    model = m3_sharding.end_eager_placement(modeling_deepseek_v3.DeepSeekV3Model(cfg, mesh, rngs=rngs))
    return transforms.apply_scan_and_remat(
        model,
        scan_layers=scan_layers,
        param_scan_axis=cfg.param_scan_axis,
        remat_policy=remat_policy,
    )


def _build_deepseek_v3_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `fp32` `DeepSeekV3Model` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  return _build_deepseek_v3_with_cfg(_DEEPSEEK_V3_MINI_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_deepseek_v3_bf16_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `bfloat16` `DeepSeekV3Model` on `mesh` for Check 9a."""
  return _build_deepseek_v3_with_cfg(_DEEPSEEK_V3_MINI_BF16_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_deepseek_v3_full_scale_abstract_model(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Evaluates abstract shapes and `PartitionSpec`s for full-scale `deepseek3-671b` (0 HBM)."""
  proj_sharding = transforms.ProjectedSharding(
      transforms.four_axis_abstract_mesh(mesh),
      rules=modeling_deepseek_v3.DeepSeekV3Sharding(),
  )

  def _construct() -> nnx.Module:
    model = modeling_deepseek_v3.DeepSeekV3Model(
        _DEEPSEEK_V3_FULL_SCALE_CFG, None, sharding=proj_sharding, rngs=nnx.Rngs(0)
    )
    return transforms.apply_scan_and_remat(
        model,
        scan_layers=scan_layers,
        param_scan_axis=_DEEPSEEK_V3_FULL_SCALE_CFG.param_scan_axis,
        remat_policy=remat_policy,
    )

  with m3_sharding.allow_unsharded_construction():
    return nnx.eval_shape(_construct)


def _build_deepseek_v3_batch(
    key: jax.Array,
    mesh: jax.sharding.Mesh,
) -> Mapping[str, jax.Array]:
  """Builds batch-sharded `(4, 8)` token, position, and segment IDs."""
  input_ids = jax.random.randint(key, (_BATCH_SIZE, _SEQ_LEN), 1, _VOCAB_SIZE, dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(_SEQ_LEN, dtype=jnp.int32), (_BATCH_SIZE, _SEQ_LEN))
  segment_ids = jnp.ones((_BATCH_SIZE, _SEQ_LEN), dtype=jnp.int32)
  batch_spec = modeling_deepseek_v3.DeepSeekV3Sharding()(
      "batch_tokens", ("batch", None), m3_sharding.TensorType.ACTIVATION
  )
  batch_sharding = jax.sharding.NamedSharding(mesh, m3_sharding.project_spec_to_mesh(batch_spec, mesh))
  return {
      "input_ids": jax.device_put(input_ids, batch_sharding),
      "positions": jax.device_put(positions, batch_sharding),
      "segment_ids": jax.device_put(segment_ids, batch_sharding),
  }


def _forward_deepseek_v3(
    model: nnx.Module,
    batch: Mapping[str, jax.Array],
) -> spec.ForwardOutput:
  """Executes `DeepSeekV3Model` forward pass (`m3/README.md` Invariants (2), (7))."""
  if not isinstance(model, modeling_deepseek_v3.DeepSeekV3Model):
    raise TypeError(f"Expected DeepSeekV3Model, got {type(model).__name__}.")
  out = model(
      batch["input_ids"],
      positions=batch["positions"],
      segment_ids=batch["segment_ids"],
  )
  assert isinstance(out.logits, jax.Array)
  return spec.ForwardOutput(primary=out.logits)


def _loss_deepseek_v3(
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


def make_deepseek_v3_conformance_spec() -> spec.ConformanceSpec:
  """Constructs the `deepseek3-671b` `ConformanceSpec` (`m3/README.md` Invariants (1)-(7))."""
  return spec.ConformanceSpec(
      model_name="deepseek3-671b",
      output_kind=spec.OutputKind.LOGITS,
      build_model=_build_deepseek_v3_model,
      build_batch=_build_deepseek_v3_batch,
      forward_fn=_forward_deepseek_v3,
      loss_fn=_loss_deepseek_v3,
      # `m3.infra.scan` replaces `nnx.Sequential` (`decoder.layers.layers.{0..N}`) with one stacked `ScannedLayers`
      # per layer kind (`decoder.layers.layers.{0,1}.*`), so Check 1 compares path-identical unscanned remat
      # variants. Checks 2-11 run `(scan=True, remat="none")`, Check 12 uses `(scan=True, remat="full")` only for
      # abstract sharding while its VJP residual check runs with `scan=False`, and `(scan=True, remat="none"|"full")`
      # forward/backward plus scanned-gradient parity for both runs are covered in
      # `tests/unit/m3/deepseek_v3_test.py::test_scanned_and_remat_forward_backward_parity`.
      scan_remat_variants=((False, "none"), (False, "full")),
      stacked_param_path_patterns=(r"^decoder\.layers\.",),
      num_scanned_blocks=_NUM_SCANNED_BLOCKS,
      expert_weight_param_patterns=(r"\.moe_block\.routed_experts\.(wi_0|wi_1|wo)$",),
      build_bf16_model=_build_deepseek_v3_bf16_model,
      bf16_atol=_BF16_ATOL,
      bf16_rtol=_BF16_RTOL,
      build_full_scale_abstract_model=_build_deepseek_v3_full_scale_abstract_model,
      skips={
          spec.CheckId.AUX_LOSS_GRAD_COUPLING: spec.SkipDeclaration(
              spec.SkipStatus.NOT_APPLICABLE,
              "DeepSeekV3Model balances routed experts with the aux-loss-free RouterBias and rejects"
              " router_aux_loss_coef > 0 (modeling_deepseek_v3.py), so there is no auxiliary loss to couple.",
          ),
          spec.CheckId.PACKING_AND_PADDING_ISOLATION: spec.SkipDeclaration(
              spec.SkipStatus.NOT_APPLICABLE,
              "DeepSeekV3Attention masks segment_ids == 0 in core/kernels.py, but DeepSeekV3Model leaves residual,"
              " MLP/MoE, and output logits unmasked at padding positions (same gap as qwen3, b/585591291).",
          ),
      },
  )


spec.register_conformance_spec(make_deepseek_v3_conformance_spec)
