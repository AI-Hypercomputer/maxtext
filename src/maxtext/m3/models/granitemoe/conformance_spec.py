# Copyright 2026 Google LLC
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

"""Conformance spec for GraniteMoE (`m3/README.md` Invariants (1)-(7))."""

from collections.abc import Mapping
import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.granitemoe import granitemoe_config
from maxtext.m3.models.granitemoe import modeling_granitemoe
from tests.unit.m3.conformance import spec
from tests.utils import m3_test_utils

_BATCH_SIZE = 4
_SEQ_LEN = 8
_BF16_ATOL = 5e-2
_BF16_RTOL = 5e-2

# Sharded dims divide the driver mesh (fsdp=2, tensor=2) and EP meshes (fsdp=2, [tensor=2,] expert=2).
_GRANITEMOE_MINI_MODEL_CFG = m3_test_utils.tiny_model_config(
    "granite-3.0-1b-a400m",
    router_aux_loss_coef=0.01,
    compute_dtype=DType.FLOAT32,
    param_dtype=DType.FLOAT32,
)
assert isinstance(_GRANITEMOE_MINI_MODEL_CFG, granitemoe_config.GraniteMoeModelConfig)
_VOCAB_SIZE = _GRANITEMOE_MINI_MODEL_CFG.vocab_size
_NUM_LAYERS = _GRANITEMOE_MINI_MODEL_CFG.num_hidden_layers

_GRANITEMOE_MINI_CFG = dataclasses.replace(
    _GRANITEMOE_MINI_MODEL_CFG.to_granitemoe_config(),
    matmul_precision="highest",
)

_GRANITEMOE_MINI_BF16_CFG = dataclasses.replace(
    _GRANITEMOE_MINI_MODEL_CFG.model_copy(update={"compute_dtype": DType.BFLOAT16}).to_granitemoe_config(),
    matmul_precision="default",
)

_GRANITEMOE_FULL_SCALE_CFG = granitemoe_config.GraniteMoeModelConfig.granite_3_0_1b_a400m().to_granitemoe_config()


def _build_granitemoe_with_cfg(
    base_cfg: modeling_granitemoe.GraniteMoeConfig,
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `GraniteMoeModel` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  if rngs is None:
    raise ValueError("rngs must be provided as a non-None nnx.Rngs instance.")
  if not isinstance(scan_layers, bool):
    raise TypeError(f"scan_layers must be bool, got {type(scan_layers).__name__}.")
  if remat_policy not in ("none", "full"):
    raise ValueError(f"remat_policy must be 'none' or 'full', got {remat_policy!r}.")
  cfg = dataclasses.replace(base_cfg, scan_layers=scan_layers, remat_policy=remat_policy)
  with jax.sharding.set_mesh(mesh):
    model = modeling_granitemoe.GraniteMoeModel(cfg, mesh=mesh, rngs=rngs)
    if remat_policy == "full":
      model.set_remat(jax.checkpoint_policies.nothing_saveable)
    return m3_sharding.end_eager_placement(model)


def _build_granitemoe_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `fp32` `GraniteMoeModel` on `mesh` (`m3/README.md` Invariants (1)-(7))."""
  return _build_granitemoe_with_cfg(_GRANITEMOE_MINI_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_granitemoe_bf16_model(
    mesh: jax.sharding.Mesh,
    rngs: nnx.Rngs,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Builds a mini `bfloat16` `GraniteMoeModel` on `mesh` for Check 9a."""
  return _build_granitemoe_with_cfg(_GRANITEMOE_MINI_BF16_CFG, mesh, rngs, scan_layers, remat_policy)


def _build_granitemoe_full_scale_abstract_model(
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    scan_layers: bool,
    remat_policy: str,
) -> nnx.Module:
  """Evaluates abstract shapes and `PartitionSpec`s for full-scale `granite-3.0-1b-a400m` (0 HBM)."""
  cfg = dataclasses.replace(_GRANITEMOE_FULL_SCALE_CFG, scan_layers=scan_layers, remat_policy=remat_policy)
  core_axes = {"data", "fsdp", "tensor", "expert"}
  for ax in mesh.axis_names:
    if ax not in core_axes and int(mesh.shape[ax]) > 1:
      raise NotImplementedError(f"Unsupported active mesh axis {ax!r} of size {mesh.shape[ax]}.")
  sharding = modeling_granitemoe.GraniteMoeSharding(
      vocab_size=cfg.vocab_size,
      num_experts=cfg.num_local_experts,
      dp_size=int(mesh.shape.get("data", 1)),
      fsdp_size=int(mesh.shape.get("fsdp", 1)),
      tp_size=int(mesh.shape.get("tensor", 1)),
      ep_size=int(mesh.shape.get("expert", 1)),
  )

  def _construct() -> nnx.Module:
    model = modeling_granitemoe.GraniteMoeModel(cfg, mesh=None, sharding=sharding, rngs=nnx.Rngs(0))
    if remat_policy == "full":
      model.set_remat(jax.checkpoint_policies.nothing_saveable)
    return model

  with nnx.use_eager_sharding(False):
    return nnx.eval_shape(_construct)


def _build_granitemoe_batch(
    key: jax.Array,
    mesh: jax.sharding.Mesh,
) -> Mapping[str, jax.Array]:
  """Builds batch-sharded `(4, 8)` token, position, and segment IDs."""
  input_ids = jax.random.randint(key, (_BATCH_SIZE, _SEQ_LEN), 1, _VOCAB_SIZE, dtype=jnp.int32)
  positions = jnp.broadcast_to(jnp.arange(_SEQ_LEN, dtype=jnp.int32), (_BATCH_SIZE, _SEQ_LEN))
  segment_ids = jnp.ones((_BATCH_SIZE, _SEQ_LEN), dtype=jnp.int32)
  sharding = modeling_granitemoe.GraniteMoeSharding.from_mesh(mesh, _GRANITEMOE_MINI_CFG)
  batch_spec = sharding("batch_tokens", ("batch", "length"), m3_sharding.TensorType.ACTIVATION)
  batch_sharding = jax.sharding.NamedSharding(mesh, m3_sharding.project_spec_to_mesh(batch_spec, mesh))
  return {
      "input_ids": jax.device_put(input_ids, batch_sharding),
      "positions": jax.device_put(positions, batch_sharding),
      "segment_ids": jax.device_put(segment_ids, batch_sharding),
  }


def _forward_granitemoe(
    model: nnx.Module,
    batch: Mapping[str, jax.Array],
) -> spec.ForwardOutput:
  """Executes `GraniteMoeModel` forward pass returning logits and `moe_lb_loss`."""
  if not isinstance(model, modeling_granitemoe.GraniteMoeModel):
    raise TypeError(f"Expected GraniteMoeModel, got {type(model).__name__}.")
  logits, aux = model(
      batch["input_ids"],
      positions=batch["positions"],
      segment_ids=batch["segment_ids"],
      return_aux=True,
  )
  assert isinstance(logits, jax.Array)
  return spec.ForwardOutput(primary=logits, aux_losses={"moe_lb_loss": aux["moe_lb_loss"]})


def _loss_granitemoe(
    out: spec.ForwardOutput,
    batch: Mapping[str, jax.Array],
    aux_weights: Mapping[str, float],
) -> jax.Array:
  """Folds `moe_lb_loss` into masked fp32 cross-entropy loss (`m3/README.md` Invariant (4))."""
  targets = jnp.roll(batch["input_ids"], shift=-1, axis=-1)
  valid_mask = (batch["segment_ids"] != 0).astype(jnp.float32)
  log_probs = jax.nn.log_softmax(out.primary.astype(jnp.float32), axis=-1)
  token_nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1).squeeze(-1)
  loss = jnp.sum(token_nll * valid_mask) / jnp.maximum(jnp.sum(valid_mask), 1.0)
  for name, weight in aux_weights.items():
    loss = loss + weight * out.aux_losses[name].astype(jnp.float32)
  return loss


def make_granitemoe_conformance_spec() -> spec.ConformanceSpec:
  """Constructs the `granite-3.0-1b-a400m` `ConformanceSpec` (`m3/README.md` Invariants (1)-(7))."""
  return spec.ConformanceSpec(
      model_name="granite-3.0-1b-a400m",
      output_kind=spec.OutputKind.LOGITS,
      build_model=_build_granitemoe_model,
      build_batch=_build_granitemoe_batch,
      forward_fn=_forward_granitemoe,
      loss_fn=_loss_granitemoe,
      scan_remat_variants=((False, "none"), (False, "full"), (True, "none"), (True, "full")),
      aux_losses={"moe_lb_loss": (r"^layers\.block_sparse_moe\.router\.weight$",)},
      stacked_param_path_patterns=(r"^layers\.",),
      num_scanned_blocks=_NUM_LAYERS,
      expert_weight_param_patterns=(r"\.block_sparse_moe\.experts\.(gate_up_proj|down_proj)$",),
      build_bf16_model=_build_granitemoe_bf16_model,
      bf16_atol=_BF16_ATOL,
      bf16_rtol=_BF16_RTOL,
      build_full_scale_abstract_model=_build_granitemoe_full_scale_abstract_model,
      skips={
          spec.CheckId.PACKING_AND_PADDING_ISOLATION: spec.SkipDeclaration(
              spec.SkipStatus.NOT_APPLICABLE,
              "GraniteMoeAttention excludes segment_ids == 0 from attention and compute_granitemoe_lb_loss masks"
              " padding tokens, but GraniteMoeModel.forward_with_details leaves residual, MoE, and output logits"
              " unmasked at padding positions (same gap as qwen3, b/585591291).",
          ),
      },
  )


spec.register_conformance_spec(make_granitemoe_conformance_spec)
