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
"""Runs DeepSeek MoE layers with MaxText's batch-split schedule inside MPMD stages.

``--batch_split`` sets MaxText's ``use_batch_split_schedule`` (``batch_split_factor=2``). Each DeepSeek MoE layer's
named computation then runs MaxText's own ``deepseek_batchsplit.batch_split_layer``. That function splits the
microbatch into two halves and interleaves one half's MoE dispatch and combine with the other half's compute, with a
hand-written VJP. This module adapts the stage to MaxText's implementation of the schedule.

MaxText wrote that code for ``shard_mode=explicit`` (``deepseek3-671b-batchsplit.yml``) and a mesh with ``data``,
``fsdp`` and ``expert`` axes. So:

  * a batch-split stage mesh is ``data x fsdp x expert``, ``data`` of size 1 (``mesh_utils.create_stage_meshes``);
  * under ``--shard_mode=auto`` each layer runs as an explicit-sharding island: :func:`apply_layer` calls
    ``batch_split_layer`` through ``jax.sharding.explicit_axes`` under the stage's abstract mesh, which turns those
    three axes Explicit inside and the layer's output back to Auto outside; under ``--shard_mode=explicit`` the stage
    already runs with Explicit axes, and it calls the layer directly;
  * the batch-split layers' weights are laid out at rest as the schedule gathers them, FSDP over ``fsdp`` alone
    (``models.leaf_shardings``' ``fsdp_only``), so entering the island moves no bytes; the other units keep their
    layout;
  * the schedule all-gathers its weights and reduce-scatters their gradients itself, and saves its own residuals, so
    the MPMD port neither pre-gathers (``models.pregather_params``) nor checkpoints (``--remat``) these layers; it
    all-gathers the weights again in the backward pass (``regather_weights_in_bwd``), or each microbatch in flight
    would hold a gathered copy;
  * its routed experts' matmuls run on Megablox (``config.py`` sets ``batch_split_use_megablox``): Shardy MPMD
    legalizes CHLO before partitioning, which expands the ``jax.lax.ragged_dot`` they use otherwise into a dense
    matmul of every routed row with every expert of the shard.

``deepseek_batchsplit.py`` itself changes for Shardy MPMD, which traces a named computation's backward apart from its
forward: the YaRN swap mask and the Splash kernel's mask information, which its custom VJPs close over, are NumPy
constants rather than traced arrays, and the YaRN frequencies are split per device as the activations are.

MaxText's batch-split layer covers a fixed DeepSeek-V3 MoE layer: MLA with a query LoRA, sigmoid routing with a bias
and node-limited (grouped) top-k, SiLU experts, a shared expert, and Splash attention (TPU only). It computes YaRN RoPE
with real arithmetic, so its layers keep DeepSeek's YaRN, whereas the dense layers get the ``rope_type=default`` that
``config.py`` pins for Shardy MPMD. :func:`check_config` refuses a model it does not build as configured.
"""

from __future__ import annotations

from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import DecoderBlockType
from maxtext.layers import moe

from maxtext.experimental.mpmd.partir import hparams as hparams_lib
from maxtext.experimental.mpmd.partir import mesh_utils

# MaxText's batch-split MoE block returns exactly two halves (`deepseek_batchsplit.moe`'s `out_specs`), so this is the
# only split it runs.
BATCH_SPLIT_FACTOR = hparams_lib.BATCH_SPLIT_FACTOR

# The axes `deepseek_batchsplit` names in its shard_maps, specs and collectives, in MaxText's `mesh_axes` order.
MESH_AXES = (mesh_utils.DATA_AXIS, mesh_utils.FSDP_AXIS, mesh_utils.EXPERT_AXIS)

# The activation and position layouts `deepseek_batchsplit.batch_split_layer` reshards its inputs to.
_BATCH_AXES = MESH_AXES
ACTIVATION_SPEC = P(_BATCH_AXES, None, None)
POSITION_SPEC = P(_BATCH_AXES, None)

_FSDP = mesh_utils.FSDP_AXIS
_EXPERT = mesh_utils.EXPERT_AXIS

# Why a batch-split stage needs at least two devices. The layer's shard_maps return weight gradients typed unreduced
# over the mesh; when every axis has size 1, jax lowers a shard_map without a manual computation and drops the
# unreduced sharding constraint, and `mlir.check_unreduced_constraint` asserts ("Expected last op to be
# sdy.sharding_constraint").
SINGLE_DEVICE_LIMITATION = (
    "MaxText's batch-split layer does not run on a single device: jax lowers a shard_map whose mesh axes all have size"
    " 1 without the unreduced sharding constraint its weight gradients carry, and then fails an internal assertion"
    " (mlir.check_unreduced_constraint)"
)

# The parameters `deepseek_batchsplit.fetch_weights` reads, with the layout `deepseek_batchsplit.gather_weights`
# expects them in (its shard_map `in_specs`), as a tree of MaxText's parameter names. The island takes exactly these:
# a layer holding any other parameter is one batch-split would train without it (`check_layer_params`).
WEIGHT_SPECS = {
    "pre_self_attention_layer_norm": {"scale": P(None)},
    "self_attention": {
        "wq_a": {"kernel": P(_FSDP, None)},
        "wq_b": {"kernel": P(_FSDP, None, None)},
        "q_norm": {"scale": P(None)},
        "wkv_a": {"kernel": P(_FSDP, None)},
        "wkv_b": {"kernel": P(_FSDP, None, None)},
        "kv_norm": {"scale": P(None)},
        "out": {"kernel": P(None, None, _FSDP)},
    },
    "post_self_attention_layer_norm": {"scale": P(None)},
    "DeepSeekMoeBlock_0": {
        "MoeBlock_0": {
            "gate": {"kernel": P(_FSDP, None), "bias": P(None)},
            "wi_0": P(_EXPERT, _FSDP, None),
            "wi_1": P(_EXPERT, _FSDP, None),
            "wo": P(_EXPERT, None, _FSDP),
        },
        "shared_experts": {
            "wi_0": {"kernel": P(_FSDP, None)},
            "wi_1": {"kernel": P(_FSDP, None)},
            "wo": {"kernel": P(None, _FSDP)},
        },
    },
}


def enabled(config: Any) -> bool:
  """Whether `config` runs MaxText's batch-split schedule (``use_batch_split_schedule``)."""
  return bool(getattr(config, "use_batch_split_schedule", False))


def is_batch_split_layer(config: Any, layer_index: int) -> bool:
  """Whether decoder layer `layer_index` runs the batch-split schedule: a DeepSeek MoE layer under ``--batch_split``."""
  return (
      enabled(config)
      and config.decoder_block == DecoderBlockType.DEEPSEEK
      and layer_index >= max(config.first_num_dense_layers, 0)
  )


def unit_names(config: Any) -> frozenset[str]:
  """The named computations (``layer<i>``) of the decoder layers that run the batch-split schedule."""
  return frozenset(
      mesh_utils.layer_name(index) for index in range(config.num_decoder_layers) if is_batch_split_layer(config, index)
  )


def check_config(config: Any, model_name: str) -> None:
  """Refuses a MaxText config whose MoE layers MaxText's batch-split layer would not compute as configured.

  ``deepseek_batchsplit`` hard-codes DeepSeek-V3's MoE layer (see the module docstring); for another setting it would
  train a different model, silently, or fail inside the schedule.

  Args:
    config: The MaxText config, with ``use_batch_split_schedule`` set.
    model_name: The model's name, for the messages.

  Raises:
    ValueError: Naming each setting the batch-split layer does not compute, and the value it needs.
  """
  if config.decoder_block != DecoderBlockType.DEEPSEEK:
    raise ValueError(
        f"{model_name}: --batch_split runs MaxText's DeepSeek batch-split layer, which only the deepseek decoder block"
        f" has; this model's is {config.decoder_block.value}."
    )
  if config.num_decoder_layers <= max(config.first_num_dense_layers, 0) or config.num_experts <= 1:
    raise ValueError(
        f"{model_name}: --batch_split splits MoE layers, and this model has none (num_decoder_layers="
        f"{config.num_decoder_layers}, first_num_dense_layers={config.first_num_dense_layers}, num_experts="
        f"{config.num_experts})."
    )
  if config.batch_split_factor != BATCH_SPLIT_FACTOR:
    raise ValueError(
        f"{model_name}: MaxText's batch-split MoE block splits a batch in {BATCH_SPLIT_FACTOR}, not"
        f" batch_split_factor={config.batch_split_factor}."
    )
  experts_per_group = config.num_experts // config.n_routing_groups if config.n_routing_groups > 0 else 0
  needed = {
      # MLA with a query LoRA (`wq_a`, `wq_b`, `q_norm`): `fetch_weights` reads them.
      "attention_type": (str(config.attention_type) == "mla", "mla"),
      "q_lora_rank": (config.q_lora_rank > 0, "> 0"),
      # `expert_selection`: sigmoid scores plus the routing bias select, the unbiased scores weigh, normalised and
      # scaled by routed_scaling_factor.
      "routed_score_func": (config.routed_score_func == "sigmoid", "sigmoid"),
      "routed_bias": (bool(config.routed_bias), "true"),
      # `expert_group_mask`: node-limited routing over the top 2 experts of each group.
      "n_routing_groups": (
          config.n_routing_groups > 0 and config.num_experts % config.n_routing_groups == 0 and experts_per_group >= 2,
          f"> 0, dividing num_experts={config.num_experts} into groups of at least 2",
      ),
      "topk_routing_group": (
          0 < config.topk_routing_group <= max(config.n_routing_groups, 0)
          and config.topk_routing_group * experts_per_group >= config.num_experts_per_tok,
          f"in [1, n_routing_groups], with at least num_experts_per_tok={config.num_experts_per_tok} experts in the"
          " selected groups",
      ),
      "shared_experts": (config.shared_experts >= 1, ">= 1"),
      # `shared_expert` and `compute_linear`: SiLU(x W0) * (x W1).
      "mlp_activations": (list(config.mlp_activations) == ["silu", "linear"], "['silu', 'linear']"),
      # Dropless: the schedule never drops a token (its own capacity factor only sizes saved residuals).
      "capacity_factor": (config.capacity_factor <= 0, "<= 0"),
      # The hyper-connection streams pass through MaxText's mHC MLP, which the schedule does not run.
      "mhc_expansion_rate": (config.mhc_expansion_rate <= 1, "1"),
      "use_indexer": (not getattr(config, "use_indexer", False), "false"),
      "engram_layers": (not getattr(config, "engram_layers", None), "[]"),
      "use_gather_mosaic_kernel": (not config.use_gather_mosaic_kernel, "false"),
      # Read by MaxText's own layers, not by the batch-split layer: its router multiplies in the compute dtype, its
      # Splash attention has no soft cap, and its SiLU is not clamped.
      "float32_gate_logits": (not config.float32_gate_logits, "false"),
      "attn_logits_soft_cap": (not config.attn_logits_soft_cap, "0"),
      "mlp_activations_limit": (config.mlp_activations_limit <= 0, "<= 0"),
      # The batch-split YaRN rotates interleaved pairs, truncates the correction range and does not scale its output.
      "rope_interleave": (bool(config.rope_interleave), "true"),
      "rope_truncate": (bool(config.rope_truncate), "true"),
      "rope_attention_scaling": (not config.rope_attention_scaling, "false"),
  }
  refused = [f"{key}={config.get_keys()[key]} (needs {need})" for key, (ok, need) in needed.items() if not ok]
  if refused:
    raise ValueError(
        f"{model_name}: MaxText's batch-split layer (--batch_split) computes DeepSeek-V3's MoE layer and would not"
        f" compute {'; '.join(refused)}."
    )


def check_layer_params(layer_params: Any, name: str) -> None:
  """Raises unless `layer_params` holds exactly the parameters :data:`WEIGHT_SPECS` lists.

  A parameter the batch-split layer does not read would get no gradient and leave the model it trains short of one
  MaxText's layer has; one it reads but the layer lacks would fail inside ``fetch_weights``.

  Args:
    layer_params: The layer's parameters (and routing bias), as a nested dict of MaxText's names.
    name: The layer's named computation, for the message.
  """
  have = {jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(layer_params)[0]}
  want = {jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_flatten_with_path(WEIGHT_SPECS)[0]}
  if have != want:
    extra, missing = sorted(have - want), sorted(want - have)
    raise ValueError(
        f"{name}: MaxText's batch-split layer reads exactly {len(want)} parameters; this layer"
        f"{' also has ' + ', '.join(extra) if extra else ''}{' and' if extra and missing else ''}"
        f"{' lacks ' + ', '.join(missing) if missing else ''}."
    )


def check_divisible(weights: dict[str, Any], mesh: Mesh) -> None:
  """Raises unless each weight's dimensions divide over the mesh axes :data:`WEIGHT_SPECS` shards them on.

  The island takes the weights in exactly that layout; an indivisible dimension (an ``emb_dim``, ``q_lora_rank`` or
  ``kv_lora_rank`` that ``fsdp`` does not divide, or ``num_experts`` that ``expert`` does not) would otherwise fail
  inside jax's resharding.
  """
  sizes = dict(mesh.shape)
  problems = []
  flat_specs = dict(jax.tree_util.tree_flatten_with_path(WEIGHT_SPECS, is_leaf=lambda x: isinstance(x, P))[0])
  for path, leaf in jax.tree_util.tree_flatten_with_path(weights)[0]:
    spec = flat_specs.get(path)
    if spec is None:
      continue
    for dim, entry in enumerate(spec):
      axes = (entry,) if isinstance(entry, str) else tuple(entry or ())
      shards = 1
      for axis in axes:
        shards *= int(sizes.get(axis, 1))
      if shards > 1 and leaf.shape[dim] % shards:
        problems.append(f"{jax.tree_util.keystr(path)} dimension {dim} ({leaf.shape[dim]}) over {axes} ({shards})")
  if problems:
    raise ValueError(
        f"MaxText's batch-split layer shards weights that these mesh axes do not divide: {'; '.join(problems)}."
    )


def explicit_mesh(mesh: Mesh) -> Mesh:
  """Returns `mesh` with every axis Explicit, the mesh ``batch_split_layer`` builds its shardings on."""
  return Mesh(mesh.devices, mesh.axis_names, axis_types=(AxisType.Explicit,) * len(mesh.axis_names))


def layer_weights(module: nnx.Module) -> dict[str, Any]:
  """Returns a DeepSeek MoE layer's parameters and routing bias as the nested dict ``fetch_weights`` reads.

  The routing bias is a ``moe.MoEBiasVar``, which the MPMD model keeps out of the trained parameters (it holds no
  gradient: the schedule only selects experts with it, as MaxText's layer does).
  """
  return nnx.to_pure_dict(nnx.state(module, (nnx.Param, moe.MoEBiasVar)))


def check_mesh(mesh: Mesh) -> None:
  """Raises unless MaxText's batch-split layer can run on `mesh`: its three axes, two devices or more, and TPUs."""
  missing_axes = [axis for axis in MESH_AXES if axis not in mesh.axis_names]
  if missing_axes:
    raise ValueError(f"The batch-split layer needs mesh axes {MESH_AXES}; {mesh.axis_names} lacks {missing_axes}.")
  if mesh.size < 2:
    raise ValueError(f"{SINGLE_DEVICE_LIMITATION}.")
  platform = mesh.devices.flat[0].platform
  if platform != "tpu":
    raise ValueError(
        f"--batch_split runs MaxText's batch-split layer, whose Splash attention is a TPU kernel: it neither runs nor"
        f" lowers on {platform} devices. Lower it against TPU devices: train_compile --compile_topology=local on"
        " Pathways, or an AOT topology such as --compile_topology=v6e:2x2 (with JAX_PLATFORMS=cpu)."
    )


def apply_layer(
    config: Any,
    mesh: Mesh,
    weights: dict[str, Any],
    hidden_states: jax.Array,
    positions: jax.Array | None,
) -> jax.Array:
  """Runs one DeepSeek MoE layer with MaxText's batch-split schedule.

  Under ``--shard_mode=auto`` as an explicit-sharding island (``jax.sharding.explicit_axes``); on a stage mesh whose
  axes are Explicit already (``--shard_mode=explicit``) it calls the layer directly.

  Args:
    config: The MaxText config (``use_batch_split_schedule`` set; :func:`check_config` passed).
    mesh: A concrete batch-split stage mesh with the :data:`MESH_AXES` axes: the layer mesh, which for ``parity.py``'s
      SPMD reference is stage 0's (never one device: :data:`SINGLE_DEVICE_LIMITATION`); its abstract mesh must be the
      one the step is traced against.
    weights: :func:`layer_weights` of the layer.
    hidden_states: ``[batch, length, emb]`` activations.
    positions: ``[batch, length]`` token positions, or None for ``0 .. length - 1``.

  Returns:
    The layer's output, ``[batch, length, emb]``: auto-sharded like the rest of the stage, or under explicit sharding
    typed as `hidden_states`.
  """
  # Imported here: the module imports MaxText's TPU kernels.
  from maxtext.models import deepseek_batchsplit  # pylint: disable=import-outside-toplevel

  check_mesh(mesh)
  check_divisible(weights, mesh)
  if positions is None:
    batch, length = hidden_states.shape[:2]
    positions = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (batch, length))
  island_mesh = explicit_mesh(mesh)
  if mesh_utils.is_explicit_mesh(mesh):
    # Under --shard_mode=explicit the stage already runs with Explicit axes: no island, only the layouts the layer
    # takes (the weights rest in them already; this also types the routing bias, which the module's rest holds).
    weights = jax.tree.map(lambda w, spec: jax.reshard(w, jax.sharding.NamedSharding(mesh, spec)), weights, WEIGHT_SPECS)
    positions = jax.reshard(positions, jax.sharding.NamedSharding(mesh, POSITION_SPEC))
    outputs = deepseek_batchsplit.batch_split_layer(
        hidden_states, weights, positions, mesh=mesh, cfg=config, regather_weights_in_bwd=True
    )
    # Typed as the layer gets them, as the island hands its outputs back: the layer keeps the size-1 `data` (and
    # `fsdp`, `expert`) axes in its batch sharding, where MaxText's layers and the batch drop them.
    return jax.reshard(outputs, jax.typeof(hidden_states).sharding)

  def island(layer_weights_arg, inputs, token_positions):
    # Each microbatch in flight would otherwise keep its own gathered copy of the weights from forward to backward.
    return deepseek_batchsplit.batch_split_layer(
        inputs, layer_weights_arg, token_positions, mesh=island_mesh, cfg=config, regather_weights_in_bwd=True
    )

  run = jax.sharding.explicit_axes(island, axes=MESH_AXES, in_sharding=(WEIGHT_SPECS, ACTIVATION_SPEC, POSITION_SPEC))
  with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
    # pylint infers explicit_axes's `f=None` overload, a lambda of one argument.
    return run(weights, hidden_states, positions)  # pylint: disable=too-many-function-args
