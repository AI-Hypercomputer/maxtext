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

"""Unit and multi-device parity tests for `maxtext.m3.core.moe`."""

import contextlib
import dataclasses
import functools
import math
import os
import re
import sys
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.kernels.ragged import ragged_sort
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.sharding import DefaultSharding, create_mesh, param_metadata
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3 import models as m3_models
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next
from maxtext.m3.train import loop as m3_train_loop
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import optax
import pytest
import qwix

# pylint: disable=g-import-not-at-top
try:
  from tokamax._src.ops.gmm_v2 import gmm_v2
  from tokamax._src.ops.gmm_v2 import tgmm_v2
except ImportError:
  from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
  from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
# pylint: enable=g-import-not-at-top

# pylint: disable=too-many-positional-arguments

_ALL_GATHER_OP_RE = re.compile(r"\ball-gather(?:-start)?\(")
_ALL_TO_ALL_OP_RE = re.compile(r"(?<![\w-])all-to-all(?:-start)?\(")
_RAGGED_ALL_TO_ALL_OP_RE = re.compile(r"(?<![\w-])ragged-all-to-all(?:-start)?\(")


def _nan_empty(shape, dtype, **kwargs):
  """Stand-in for `jax.lax.empty` that makes uninitialized memory visible as NaN."""
  del kwargs
  return jnp.full(shape, jnp.nan, dtype=dtype)


def _make_routing_inputs(
    batch: int = 4,
    length: int = 6,
    embed: int = 16,
    num_experts: int = 4,
    top_k: int = 2,
    *,
    dtype=jnp.float32,
    seed: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds deterministic `(x, weights, indices, probs)` routing inputs."""
  k0, k1, k2 = jax.random.split(jax.random.key(seed), 3)
  x = jax.random.normal(k0, (batch, length, embed), dtype=dtype)
  logits = jax.random.normal(k1, (batch, length, num_experts), dtype=jnp.float32)
  probs = jax.nn.softmax(logits, axis=-1)
  top_vals, indices = jax.lax.top_k(probs, top_k)
  weights = (top_vals / jnp.sum(top_vals, axis=-1, keepdims=True)).astype(dtype)
  # Ensure deterministic tie-free unique indices per token even under random collisions.
  noise = jax.random.uniform(k2, logits.shape, minval=0.0, maxval=1e-3)
  _, indices = jax.lax.top_k(probs + noise, top_k)
  return x, weights, indices.astype(jnp.int32), probs


def _make_expert_weights(
    num_experts: int = 4,
    embed: int = 16,
    mlp: int = 12,
    *,
    dtype=jnp.float32,
    seed: int = 10,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds deterministic `(wi_0, wi_1, wo)` expert weights with `1 / sqrt(fan_in)` scaling."""
  k0, k1, k2 = jax.random.split(jax.random.key(seed), 3)
  in_scale = 1.0 / math.sqrt(embed)
  mlp_scale = 1.0 / math.sqrt(mlp)
  wi_0 = (jax.random.normal(k0, (num_experts, embed, mlp), dtype=jnp.float32) * in_scale).astype(dtype)
  wi_1 = (jax.random.normal(k1, (num_experts, embed, mlp), dtype=jnp.float32) * in_scale).astype(dtype)
  wo = (jax.random.normal(k2, (num_experts, mlp, embed), dtype=jnp.float32) * mlp_scale).astype(dtype)
  return wi_0, wi_1, wo


def _cpu_ragged_all_to_all_ref(
    operand: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    axis_name: str | tuple[str, ...],
) -> jax.Array:
  """Pure-JAX collective reference matching `jax.lax.ragged_all_to_all` semantics on CPU."""
  ep_size = send_sizes.shape[0]
  in_len = operand.shape[0]
  out_len = output.shape[0]
  cap = max(1, min(int(in_len), int(out_len)))
  col = jnp.arange(cap, dtype=jnp.int32)[None, :]
  gather_idx = input_offsets[:, None] + col
  valid_send = col < send_sizes[:, None]
  safe_gather = jnp.clip(gather_idx, 0, max(int(in_len) - 1, 0))
  bcast_send = jnp.reshape(valid_send, (ep_size, cap) + (1,) * (operand.ndim - 1))
  staged = jnp.where(bcast_send, operand[safe_gather], jnp.zeros((), dtype=operand.dtype))
  recvd = jax.lax.all_to_all(staged, axis_name, split_axis=0, concat_axis=0)
  local_out_offsets = jax.lax.all_to_all(output_offsets[:, None], axis_name, split_axis=0, concat_axis=0)[:, 0]

  row_idx = jnp.arange(out_len, dtype=jnp.int32)
  out = output
  for src in range(ep_size):
    rel = row_idx - local_out_offsets[src]
    in_chunk = (rel >= 0) & (rel < recv_sizes[src])
    safe_rel = jnp.clip(rel, 0, cap - 1)
    bcast_chunk = jnp.reshape(in_chunk, (out_len,) + (1,) * (operand.ndim - 1))
    out = jnp.where(bcast_chunk, recvd[src, safe_rel], out)
  return out


class _ToyMoELayer(nnx.Module):
  """Minimal NNX MoE layer used to verify `ScannedLayers` + `MoEExecutor` integration."""

  def __init__(self, num_experts: int, embed: int, mlp: int, config, sharding: DefaultSharding, *, rngs: nnx.Rngs):
    self.num_experts = num_experts
    self.executor = m3_moe.moe_from_config(config, sharding)
    self.router = nnx.Linear(
        embed,
        num_experts,
        use_bias=False,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        kernel_metadata=param_metadata(sharding, "router", ("embed", None)),
        rngs=rngs,
    )
    expert_init = nnx.initializers.lecun_normal(batch_axis=(0,))
    self.wi_0 = nnx.Param(
        expert_init(rngs.params(), (num_experts, embed, mlp), jnp.float32),
        **param_metadata(sharding, "wi_0", ("experts", "expert_embed", "expert_mlp")),
    )
    self.wi_1 = nnx.Param(
        expert_init(rngs.params(), (num_experts, embed, mlp), jnp.float32),
        **param_metadata(sharding, "wi_1", ("experts", "expert_embed", "expert_mlp")),
    )
    self.wo = nnx.Param(
        expert_init(rngs.params(), (num_experts, mlp, embed), jnp.float32),
        **param_metadata(sharding, "wo", ("experts", "expert_mlp", "expert_embed")),
    )

  def __call__(self, x: jax.Array) -> jax.Array:
    probs = jax.nn.softmax(self.router(x), axis=-1)
    vals, idx = jax.lax.top_k(probs, 2)
    weights = vals / jnp.sum(vals, axis=-1, keepdims=True)
    return x + self.executor(x, weights, idx, self.wi_0[...], self.wi_1[...], self.wo[...])


class ValidateAndResolveMoETest(parameterized.TestCase):
  """Tests static `MoEExecutor` resolution, NNX graphdef staticness, and fail-closed validation."""

  def test_removed_barriers_and_aliases(self):
    for name in (
        "Executor",
        "executor_from_config",
        "forward_optimization_barrier",
        "backward_optimization_barrier",
        "backward_wgrad_tie",
    ):
      self.assertFalse(hasattr(m3_moe, name), msg=f"Unexpected legacy alias/helper {name!r} present on moe module.")

  @parameterized.named_parameters(
      ("dense_all_false", False, False, False, False, "dense"),
      ("dense_megablox_ignored", False, True, False, False, "dense"),
      ("dense_tokamax_v1_ignored", False, False, True, False, "dense"),
      ("dense_tokamax_v1_and_megablox_ignored", False, True, True, False, "dense"),
      ("dense_tokamax_v2_ignored", False, False, True, True, "dense"),
      ("dense_tokamax_v2_and_megablox_ignored", False, True, True, True, "dense"),
      ("ragged_dot", True, False, False, False, "ragged_dot"),
      ("tokamax_v1_without_megablox", True, False, True, False, "tokamax"),
      ("tokamax_v1_with_megablox", True, True, True, False, "tokamax"),
      ("gmm_v2_without_megablox", True, False, True, True, "gmm_v2"),
      ("gmm_v2_with_megablox", True, True, True, True, "gmm_v2"),
  )
  def test_flag_matrix_matches_legacy_precedence(self, sparse_matmul, megablox, use_tokamax_gmm, use_gmm_v2, expected):
    cfg = SimpleNamespace(
        num_experts=8,
        sparse_matmul=sparse_matmul,
        megablox=megablox,
        use_tokamax_gmm=use_tokamax_gmm,
        use_gmm_v2=use_gmm_v2,
        capacity_factor=1.25,
        ragged_buffer_factor=1.5,
        use_ragged_sort=(expected in m3_moe.SHARDED_EXECUTOR_KINDS),
    )
    resolved = m3_moe.moe_from_config(cfg)
    self.assertEqual(resolved.kind, expected)
    self.assertEqual(resolved.capacity_factor, 1.25)
    self.assertEqual(resolved.ragged_buffer_factor, 1.5)
    self.assertIsInstance(hash(resolved), int)
    if expected in m3_moe.SHARDED_EXECUTOR_KINDS:
      self.assertEqual(resolved.batch, ("data", "fsdp", "fsdp_transpose", "expert"))
      self.assertEqual(resolved.experts, "expert")
      self.assertEqual(resolved.mlp, ("tensor", "tensor_sequence"))
    else:
      self.assertIsNone(resolved.experts)

    # EP = CP: the token shards along the expert axis are slices of the sequence, not of the batch.
    ecp_exec = m3_moe.moe_from_config(
        SimpleNamespace(num_experts=8, sparse_matmul=True, megablox=False, use_tokamax_gmm=True),
        m3_sharding.EPasCP(),
    )
    self.assertEqual(ecp_exec.batch, ("data", "fsdp", "fsdp_transpose"))
    self.assertEqual(ecp_exec.length, ("context", "expert"))
    self.assertEqual(ecp_exec.experts, "expert")

  @parameterized.named_parameters(
      ("sparse_megablox_only", True, True, False, False, "megablox"),
      ("sparse_gmm_v2_without_tokamax_megablox_false", True, False, False, True, "use_gmm_v2.*use_tokamax_gmm"),
      ("sparse_gmm_v2_without_tokamax_megablox_true", True, True, False, True, "use_gmm_v2.*use_tokamax_gmm"),
      ("dense_gmm_v2_without_tokamax_megablox_false", False, False, False, True, "use_gmm_v2.*use_tokamax_gmm"),
      ("dense_gmm_v2_without_tokamax_megablox_true", False, True, False, True, "use_gmm_v2.*use_tokamax_gmm"),
  )
  def test_flag_matrix_refuses_unsupported_combinations(
      self, sparse_matmul, megablox, use_tokamax_gmm, use_gmm_v2, pattern
  ):
    cfg = SimpleNamespace(
        num_experts=8,
        sparse_matmul=sparse_matmul,
        megablox=megablox,
        use_tokamax_gmm=use_tokamax_gmm,
        use_gmm_v2=use_gmm_v2,
    )
    with self.assertRaisesRegex(ValueError, pattern):
      m3_moe.validate_moe_config(cfg)
    with self.assertRaisesRegex(ValueError, pattern):
      m3_moe.moe_from_config(cfg)

  def test_from_settings_refuses_unresolved_kernel_and_unsharded_ragged_dot(self):
    with self.assertRaisesRegex(ValueError, "kernel is None"):
      m3_moe.MoEExecutor.from_settings(MoEConfig(), sharding=DefaultSharding())
    for kind in ("ragged_dot", "dense"):
      with self.subTest(kind=kind):
        resolved_moe = MoEConfig(use_ragged_sort=True).model_copy(update={"kernel": kind})
        with self.assertRaisesRegex(ValueError, "use_ragged_sort"):
          m3_moe.MoEExecutor.from_settings(resolved_moe, sharding=DefaultSharding())
        with self.assertRaisesRegex(ValueError, "use_ragged_sort"):
          m3_moe.MoEExecutor(kind=kind, use_ragged_sort=True)
    if jax.device_count() < 2:
      self.skipTest(f"needs at least 2 devices, found {jax.device_count()}")
    mesh = create_mesh(ici={"expert": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "Expert parallelism"):
        m3_moe.MoEExecutor.from_settings(MoEConfig(kernel="ragged_dot"), sharding=DefaultSharding())
      executor = m3_moe.MoEExecutor.from_settings(
          MoEConfig(kernel="ragged_dot"), sharding=DefaultSharding(), allow_sharded_ragged_dot=True
      )
    self.assertEqual(executor.kind, "ragged_dot")

  def test_resolve_executor_prefers_typed_settings(self):
    # The legacy settings select Megablox, which m3 refuses; typed settings are used instead and the legacy ones
    # are not read.
    cfg = SimpleNamespace(num_experts=8, megablox=True)
    with self.assertRaisesRegex(ValueError, "megablox"):
      m3_moe.resolve_executor(cfg, DefaultSharding())
    typed = m3_moe.resolve_executor(cfg, DefaultSharding(), moe=MoEConfig(kernel="gmm_v2", capacity_factor=1.5))
    self.assertEqual((typed.kind, typed.capacity_factor), ("gmm_v2", 1.5))
    resolved = m3_moe.resolve_executor(cfg, DefaultSharding(), moe=MoEConfig(), default_kernel="gmm_v2")
    self.assertEqual(resolved.kind, "gmm_v2")
    with self.assertRaisesRegex(ValueError, "kernel is None"):
      m3_moe.resolve_executor(cfg, DefaultSharding(), moe=MoEConfig())

  def test_dense_models_and_default_legacy_knobs_pass_validation(self):
    # Dense models (num_experts=1) with base.yml defaults (megablox=True, TP > 1) remain valid.
    m3_moe.validate_moe_config(
        SimpleNamespace(
            num_experts=1,
            sparse_matmul=True,
            megablox=True,
            use_tokamax_gmm=False,
            use_gmm_v2=False,
            use_random_routing=False,
            eval_ragged_buffer_factor=-1.0,
            moe_dropless_fallback=None,
            ici_tensor_parallelism=2,
        )
    )
    # Raw YAML safe_load parses `moe_dropless_fallback: None` as the string "None"; treat default-off cleanly.
    m3_moe.validate_moe_config(
        SimpleNamespace(
            num_experts=8,
            sparse_matmul=True,
            megablox=False,
            use_tokamax_gmm=True,
            use_gmm_v2=True,
            use_random_routing=False,
            eval_ragged_buffer_factor=-1.0,
            moe_dropless_fallback="None",
        )
    )
    # Direct moe_from_config without num_experts still fails closed on unsharded ragged_dot with TP > 1 or megablox=True.
    with self.assertRaisesRegex(ValueError, "tensor parallelism.*gmm_v2 or tokamax"):
      m3_moe.moe_from_config(SimpleNamespace(sparse_matmul=True, use_tokamax_gmm=False, ici_tensor_parallelism=2))
    with self.assertRaisesRegex(ValueError, "megablox"):
      m3_moe.moe_from_config(SimpleNamespace(sparse_matmul=True, megablox=True, use_tokamax_gmm=False))

  def test_survives_nnx_split_and_merge_as_static_metadata(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    cfg = SimpleNamespace(sparse_matmul=True, use_tokamax_gmm=True)
    with jax.set_mesh(mesh):
      layer = _ToyMoELayer(4, 16, 12, cfg, DefaultSharding(), rngs=nnx.Rngs(0))
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)
      self.assertEqual(len(jax.tree.leaves(rest)), 0)
      self.assertEqual(len(jax.tree.leaves(params)), 4)
      restored = nnx.merge(graphdef, params, rest)
      self.assertEqual(restored.executor, layer.executor)

  @parameterized.named_parameters(
      ("zero_capacity", SimpleNamespace(num_experts=4, capacity_factor=0.0), ValueError, "capacity_factor"),
      (
          "zero_ragged_buffer",
          SimpleNamespace(num_experts=4, ragged_buffer_factor=0.0),
          ValueError,
          "ragged_buffer_factor",
      ),
      (
          "ring_of_experts",
          SimpleNamespace(num_experts=4, use_ring_of_experts=True),
          NotImplementedError,
          "use_ring_of_experts",
      ),
      (
          "ragged_sort_without_gmm",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, use_ragged_sort=True),
          ValueError,
          "use_ragged_sort",
      ),
      (
          "ep_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_expert_parallelism=2),
          ValueError,
          "Expert parallelism.*gmm_v2 or tokamax",
      ),
      (
          "tp_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_tensor_parallelism=2),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "tsp_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_tensor_sequence_parallelism=2),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "dcn_tp_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, dcn_tensor_parallelism=2),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "dcn_tsp_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, dcn_tensor_sequence_parallelism=2),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "megablox_without_tokamax",
          SimpleNamespace(num_experts=4, sparse_matmul=True, megablox=True, use_tokamax_gmm=False),
          ValueError,
          "megablox",
      ),
      (
          "use_random_routing_enabled",
          SimpleNamespace(num_experts=4, use_tokamax_gmm=True, use_gmm_v2=True, use_random_routing=True),
          ValueError,
          "use_random_routing",
      ),
      (
          "use_random_routing_even_dense",
          SimpleNamespace(num_experts=1, use_random_routing=True),
          ValueError,
          "use_random_routing",
      ),
      (
          "eval_ragged_buffer_factor_positive",
          SimpleNamespace(num_experts=4, use_tokamax_gmm=True, use_gmm_v2=True, eval_ragged_buffer_factor=1.5),
          ValueError,
          "eval_ragged_buffer_factor",
      ),
      (
          "eval_ragged_buffer_factor_zero",
          SimpleNamespace(num_experts=4, use_tokamax_gmm=True, use_gmm_v2=True, eval_ragged_buffer_factor=0.0),
          ValueError,
          "eval_ragged_buffer_factor",
      ),
      (
          "moe_dropless_fallback_layer",
          SimpleNamespace(num_experts=4, use_tokamax_gmm=True, use_gmm_v2=True, moe_dropless_fallback="layer"),
          ValueError,
          "moe_dropless_fallback",
      ),
      (
          "moe_dropless_fallback_step",
          SimpleNamespace(num_experts=4, use_tokamax_gmm=True, use_gmm_v2=True, moe_dropless_fallback="step"),
          ValueError,
          "moe_dropless_fallback",
      ),
      (
          "use_te_grouped_gemm_enabled",
          SimpleNamespace(num_experts=4, use_te_grouped_gemm=True),
          ValueError,
          "use_te_grouped_gemm",
      ),
      (
          "ici_ep_auto_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_expert_parallelism=-1),
          ValueError,
          "Expert parallelism.*gmm_v2 or tokamax",
      ),
      (
          "dcn_ep_auto_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, dcn_expert_parallelism=-1),
          ValueError,
          "Expert parallelism.*gmm_v2 or tokamax",
      ),
      (
          "ici_tp_auto_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_tensor_parallelism=-1),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "ici_tsp_auto_without_sharded_backend",
          SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=False, ici_tensor_sequence_parallelism=-1),
          ValueError,
          "tensor parallelism.*gmm_v2 or tokamax",
      ),
      (
          "te_moe_block_enabled",
          SimpleNamespace(num_experts=4, te_moe_block=True),
          ValueError,
          "te_moe_block",
      ),
      (
          "moe_flat_fsdp_weights_enabled",
          SimpleNamespace(num_experts=4, moe_flat_fsdp_weights=True),
          ValueError,
          "moe_flat_fsdp_weights",
      ),
      (
          "shard_exp_on_fsdp_enabled",
          SimpleNamespace(num_experts=4, shard_exp_on_fsdp=True),
          ValueError,
          "shard_exp_on_fsdp",
      ),
      (
          "shard_embed_moe_on_fsdp_enabled",
          SimpleNamespace(num_experts=4, shard_embed_moe_on_fsdp=True),
          ValueError,
          "shard_embed_moe_on_fsdp",
      ),
      (
          "use_2d_fsdp_sharding_enabled",
          SimpleNamespace(num_experts=4, use_2d_fsdp_sharding=True),
          ValueError,
          "use_2d_fsdp_sharding",
      ),
      (
          "moe_fsdp_use_two_stage_all_gather_enabled",
          SimpleNamespace(num_experts=4, moe_fsdp_use_two_stage_all_gather=True),
          ValueError,
          "moe_fsdp_use_two_stage_all_gather",
      ),
      (
          "moe_wo_fsdp_on_mlp_enabled",
          SimpleNamespace(num_experts=4, moe_wo_fsdp_on_mlp=True),
          ValueError,
          "moe_wo_fsdp_on_mlp",
      ),
      (
          "num_moe_token_chunks_gt_1",
          SimpleNamespace(num_experts=4, num_moe_token_chunks=2),
          ValueError,
          "num_moe_token_chunks",
      ),
      (
          "moe_use_fused_gmm3d_enabled",
          SimpleNamespace(num_experts=4, moe_use_fused_gmm3d=True),
          ValueError,
          "moe_use_fused_gmm3d",
      ),
      (
          "expert_replicas_per_device_gt_0",
          SimpleNamespace(num_experts=4, expert_replicas_per_device=2),
          ValueError,
          "expert_replicas_per_device",
      ),
      (
          "moe_dispatch_no_expert_sharding_enabled",
          SimpleNamespace(num_experts=4, moe_dispatch_no_expert_sharding=True),
          ValueError,
          "moe_dispatch_no_expert_sharding",
      ),
      (
          "moe_use_megatron_seq_aux_loss_enabled",
          SimpleNamespace(num_experts=4, moe_use_megatron_seq_aux_loss=True),
          ValueError,
          "moe_use_megatron_seq_aux_loss",
      ),
      (
          "moe_exclude_padding_from_routing_enabled",
          SimpleNamespace(num_experts=4, moe_exclude_padding_from_routing=True),
          ValueError,
          "moe_exclude_padding_from_routing",
      ),
      (
          "float32_weight_sum_disabled",
          SimpleNamespace(num_experts=4, float32_weight_sum=False),
          ValueError,
          "float32_weight_sum",
      ),
      (
          "float32_gate_logits_enabled",
          SimpleNamespace(num_experts=4, float32_gate_logits=True),
          ValueError,
          "float32_gate_logits",
      ),
      (
          "fp8_moe_enabled",
          SimpleNamespace(num_experts=4, fp8_moe=True),
          ValueError,
          "fp8_moe",
      ),
      (
          "fp8_moe_fake_quant_enabled",
          SimpleNamespace(num_experts=4, fp8_moe_fake_quant=True),
          ValueError,
          "fp8_moe_fake_quant",
      ),
      (
          "moe_quantize_dispatch_fwd_method_set",
          SimpleNamespace(num_experts=4, moe_quantize_dispatch_fwd_method="rowwise"),
          ValueError,
          "moe_quantize_dispatch_fwd_method",
      ),
      (
          "moe_pin_sparse_core_all_gathers_enabled",
          SimpleNamespace(num_experts=4, moe_pin_sparse_core_all_gathers=True),
          ValueError,
          "moe_pin_sparse_core_all_gathers",
      ),
      (
          "use_custom_sort_vjp_disabled",
          SimpleNamespace(num_experts=4, use_custom_sort_vjp=False),
          ValueError,
          "use_custom_sort_vjp",
      ),
      (
          "merge_gating_gmm_enabled",
          SimpleNamespace(num_experts=4, merge_gating_gmm=True),
          ValueError,
          "merge_gating_gmm",
      ),
      (
          "moe_tc_combine_enabled",
          SimpleNamespace(num_experts=4, moe_tc_combine=True),
          ValueError,
          "moe_tc_combine",
      ),
      (
          "moe_tc_permute_enabled",
          SimpleNamespace(num_experts=4, moe_tc_permute=True),
          ValueError,
          "moe_tc_permute",
      ),
      (
          "te_gmm_quantization_set",
          SimpleNamespace(num_experts=4, te_gmm_quantization="te_mxfp8"),
          ValueError,
          "te_gmm_quantization",
      ),
      (
          "te_ep_overflow_check_every_n_steps_non_default",
          SimpleNamespace(num_experts=4, te_ep_overflow_check_every_n_steps=10),
          ValueError,
          "te_ep_overflow_check_every_n_steps",
      ),
      (
          "moe_weight_quantization_granularity_non_default",
          SimpleNamespace(num_experts=4, moe_weight_quantization_granularity="per_tensor"),
          ValueError,
          "moe_weight_quantization_granularity",
      ),
      (
          "moe_routing_index_math_non_default",
          SimpleNamespace(num_experts=4, moe_routing_index_math="count"),
          ValueError,
          "moe_routing_index_math",
      ),
      (
          "wi_tile_fwd_batch_seq_non_default",
          SimpleNamespace(num_experts=4, wi_tile_fwd_batch_seq=256),
          ValueError,
          "wi_tile_fwd_batch_seq",
      ),
      (
          "use_gmm_v2_heuristic_tiling_enabled",
          SimpleNamespace(num_experts=4, use_gmm_v2_heuristic_tiling=True),
          ValueError,
          "use_gmm_v2_heuristic_tiling",
      ),
      (
          "ragged_sort_use_single_sparsecore_enabled",
          SimpleNamespace(num_experts=4, ragged_sort_use_single_sparsecore=True),
          ValueError,
          "ragged_sort_use_single_sparsecore",
      ),
  )
  def test_fails_closed_on_invalid_configs(self, cfg, exc_type, pattern):
    with self.assertRaisesRegex(exc_type, pattern):
      m3_moe.validate_moe_config(cfg)
    with self.assertRaisesRegex(exc_type, pattern):
      m3_moe.moe_from_config(cfg)

  def test_ragged_dot_active_mesh_and_fsdp_autofill_validation(self):
    # Valid fsdp=-1, expert=1, tensor=1 with ragged_dot continues to resolve cleanly.
    cfg_valid_fsdp = SimpleNamespace(
        num_experts=8,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
        ici_fsdp_parallelism=-1,
        dcn_data_parallelism=-1,
        ici_expert_parallelism=1,
        ici_tensor_parallelism=1,
    )
    m3_moe.validate_moe_config(cfg_valid_fsdp)
    self.assertEqual(m3_moe.moe_from_config(cfg_valid_fsdp).kind, "ragged_dot")

  def test_ragged_dot_active_mesh_and_sharding_multidevice(self):
    if jax.device_count() < 2:
      self.skipTest(f"Requires >= 2 devices; got {jax.device_count()}.")
    cfg_valid_fsdp = SimpleNamespace(
        num_experts=8,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
        ici_fsdp_parallelism=-1,
        dcn_data_parallelism=-1,
        ici_expert_parallelism=1,
        ici_tensor_parallelism=1,
    )
    mesh_fsdp2 = create_mesh(ici={"fsdp": 2, "expert": 1, "tensor": 1}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh_fsdp2):
      self.assertEqual(m3_moe.moe_from_config(cfg_valid_fsdp).kind, "ragged_dot")

    for bad_ici in ({"expert": 2}, {"tensor": 2}, {"tensor_sequence": 2}):
      mesh_bad = create_mesh(ici=bad_ici, devices=jax.devices()[:2])
      cfg_plain = SimpleNamespace(num_experts=4, sparse_matmul=True, megablox=False, use_tokamax_gmm=False)
      with self.assertRaisesRegex(ValueError, "gmm_v2 or tokamax"):
        m3_moe.validate_moe_config(cfg_plain, mesh=mesh_bad)
      with jax.set_mesh(mesh_bad):
        with self.assertRaisesRegex(ValueError, "gmm_v2 or tokamax"):
          m3_moe.moe_from_config(cfg_plain)
        with self.assertRaisesRegex(ValueError, "gmm_v2 or tokamax"):
          m3_moe.validate_moe_config(cfg_plain)

    class _ContextAsExpertSharding(m3_moe.Sharding):

      def map_axis(self, axis, tensor_name, tensor_type=m3_moe.TensorType.WEIGHT):
        del tensor_name, tensor_type
        return "context" if axis == "experts" else None

    mesh_ctx2 = create_mesh(ici={"context": 2}, devices=jax.devices()[:2])
    cfg_ctx = SimpleNamespace(num_experts=4, sparse_matmul=True, megablox=False, use_tokamax_gmm=False)
    with jax.set_mesh(mesh_ctx2):
      with self.assertRaisesRegex(ValueError, "gmm_v2 or tokamax"):
        m3_moe.moe_from_config(cfg_ctx, _ContextAsExpertSharding())

  def test_dual_driver_entrypoints_validate_moe_config(self):
    mesh = create_mesh(devices=jax.devices()[:1])
    for bad_fields, exc_type, pattern in (
        ({"use_ring_of_experts": True}, NotImplementedError, "use_ring_of_experts"),
        ({"use_tokamax_gmm": False, "use_gmm_v2": False, "megablox": True}, ValueError, "megablox"),
        (
            {"use_tokamax_gmm": False, "use_gmm_v2": False, "megablox": False, "ici_expert_parallelism": -1},
            ValueError,
            "Expert parallelism",
        ),
        (
            {"use_tokamax_gmm": False, "use_gmm_v2": False, "megablox": False, "ici_tensor_parallelism": -1},
            ValueError,
            "tensor parallelism",
        ),
        ({"use_random_routing": True}, ValueError, "use_random_routing"),
        ({"eval_ragged_buffer_factor": 1.5}, ValueError, "eval_ragged_buffer_factor"),
        ({"moe_dropless_fallback": "layer"}, ValueError, "moe_dropless_fallback"),
        ({"moe_flat_fsdp_weights": True}, ValueError, "moe_flat_fsdp_weights"),
        ({"float32_weight_sum": False}, ValueError, "float32_weight_sum"),
    ):
      cfg_kw = {
          "use_m3_model": True,
          "model_name": "qwen3.8-flash-next-mini",
          "num_experts": 8,
          "sparse_matmul": True,
          "use_tokamax_gmm": True,
          "use_gmm_v2": True,
      }
      cfg_kw.update(bad_fields)
      bad_cfg = SimpleNamespace(**cfg_kw)
      with self.assertRaisesRegex(exc_type, pattern):
        model_creation_utils.create_model(bad_cfg, mesh, rngs=nnx.Rngs(0))
      with self.assertRaisesRegex(exc_type, pattern):
        m3_train_loop.train_loop(bad_cfg)

    # Dense default base.yml config (megablox=True, num_experts=1) must not trigger MoE backend refusals.
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    dense_cfg = pyconfig.initialize(
        ["", base_yml, "model_name=qwen3-0.6b", "use_m3_model=true", "skip_jax_distributed_system=true"]
    )
    m3_models.validate_model_moe_config(dense_cfg)
    m3_moe.validate_moe_config(dense_cfg)
    self.assertEqual(m3_moe.unsupported_moe_settings(dense_cfg), {})

  @parameterized.named_parameters(("tpu", "tpu"), ("cpu", "cpu"))
  def test_pyconfig_default_backend_resolution(self, hw):
    """Verifies the default mini pyconfig resolves to sharded gmm_v2 (with optional ragged_sort) on TPU and CPU."""
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    # The qwen3.8-flash-next-mini preset sets megablox=False, use_tokamax_gmm=True, use_gmm_v2=True
    # on both TPU and CPU, enabling sharded EP/TP and ragged_sort.
    for overrides, expect_rsort in (
        (["ici_expert_parallelism=2"], False),
        (["ici_tensor_parallelism=2"], False),
        (["ici_expert_parallelism=2", "ici_tensor_parallelism=2", "use_ragged_sort=True"], True),
    ):
      cfg = pyconfig.initialize(
          [
              "",
              base_yml,
              "model_name=qwen3.8-flash-next-mini",
              f"hardware={hw}",
              "per_device_batch_size=1",
              "skip_jax_distributed_system=true",
          ]
          + overrides
      )
      m3_moe.validate_moe_config(cfg)
      exec_gmm = m3_moe.moe_from_config(cfg, DefaultSharding())
      self.assertEqual(exec_gmm.kind, "gmm_v2")
      self.assertEqual(exec_gmm.experts, "expert")
      self.assertEqual(exec_gmm.mlp, ("tensor", "tensor_sequence"))
      self.assertEqual(exec_gmm.use_ragged_sort, expect_rsort)

  def test_pyconfig_backend_resolution_and_legacy_knobs(self):
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

    # Disabling use_gmm_v2 while keeping use_tokamax_gmm=True resolves to tokamax v1.
    cfg_tok = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=qwen3.8-flash-next-mini",
            "override_model_config=true",
            "use_tokamax_gmm=true",
            "use_gmm_v2=false",
            "skip_jax_distributed_system=true",
        ]
    )
    self.assertEqual(m3_moe.moe_from_config(cfg_tok, DefaultSharding()).kind, "tokamax")

    # Disabling both use_tokamax_gmm and megablox selects unsharded ragged_dot (EP=1/TP=1 valid, EP>1 refused).
    for hw in ("tpu", "cpu"):
      cfg_rdot = pyconfig.initialize(
          [
              "",
              base_yml,
              "model_name=qwen3.8-flash-next-mini",
              "override_model_config=true",
              f"hardware={hw}",
              "megablox=false",
              "use_tokamax_gmm=false",
              "use_gmm_v2=false",
              "skip_jax_distributed_system=true",
          ]
      )
      self.assertEqual(m3_moe.moe_from_config(cfg_rdot, DefaultSharding()).kind, "ragged_dot")

      cfg_rdot_ep = pyconfig.initialize(
          [
              "",
              base_yml,
              "model_name=qwen3.8-flash-next-mini",
              "override_model_config=true",
              f"hardware={hw}",
              "megablox=false",
              "use_tokamax_gmm=false",
              "use_gmm_v2=false",
              "ici_expert_parallelism=2",
              "skip_jax_distributed_system=true",
          ]
      )
      with self.assertRaisesRegex(ValueError, "Expert parallelism.*gmm_v2 or tokamax"):
        m3_moe.validate_moe_config(cfg_rdot_ep)
      with self.assertRaisesRegex(ValueError, "Expert parallelism.*gmm_v2 or tokamax"):
        m3_moe.moe_from_config(cfg_rdot_ep, DefaultSharding())

    # Legacy megablox=True without use_tokamax_gmm=True is refused by name instead of becoming gmm_v2.
    cfg_mblx = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=qwen3.8-flash-next-mini",
            "override_model_config=true",
            "hardware=tpu",
            "megablox=true",
            "use_tokamax_gmm=false",
            "use_gmm_v2=false",
            "skip_jax_distributed_system=true",
        ]
    )
    with self.assertRaisesRegex(ValueError, "megablox"):
      m3_moe.validate_moe_config(cfg_mblx)
    with self.assertRaisesRegex(ValueError, "megablox"):
      m3_moe.moe_from_config(cfg_mblx, DefaultSharding())

    # Stock qwen3.8-flash-next-mini pyconfig has zero unsupported MoE settings.
    cfg_default_mini = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=qwen3.8-flash-next-mini",
            "hardware=tpu",
            "skip_jax_distributed_system=true",
        ]
    )
    self.assertEqual(m3_moe.unsupported_moe_settings(cfg_default_mini), {})

  # Each refusal needs its own pyconfig.initialize, so the cases run as separate (parallelizable) tests.
  @parameterized.named_parameters(
      ("use_random_routing", ["ici_expert_parallelism=2", "use_random_routing=true"], "use_random_routing"),
      (
          "eval_ragged_buffer_factor",
          ["ici_expert_parallelism=2", "eval_ragged_buffer_factor=1.5", "ragged_buffer_factor=1.5"],
          "eval_ragged_buffer_factor",
      ),
      (
          "moe_dropless_fallback",
          [
              "ici_expert_parallelism=2",
              "moe_dropless_fallback=layer",
              "ragged_buffer_factor=1.5",
              "use_ragged_sort=true",
          ],
          "moe_dropless_fallback",
      ),
      (
          "auto_ep_with_ragged_dot",
          [
              "override_model_config=true",
              "use_tokamax_gmm=false",
              "use_gmm_v2=false",
              "megablox=false",
              "ici_fsdp_parallelism=1",
              "ici_expert_parallelism=-1",
          ],
          "Expert parallelism.*gmm_v2 or tokamax",
      ),
      ("moe_flat_fsdp_weights", ["ici_expert_parallelism=2", "moe_flat_fsdp_weights=true"], "moe_flat_fsdp_weights"),
      ("shard_exp_on_fsdp", ["ici_expert_parallelism=2", "shard_exp_on_fsdp=true"], "shard_exp_on_fsdp"),
      ("use_2d_fsdp_sharding", ["ici_expert_parallelism=2", "use_2d_fsdp_sharding=true"], "use_2d_fsdp_sharding"),
      (
          "moe_fsdp_use_two_stage_all_gather",
          ["ici_expert_parallelism=2", "moe_fsdp_use_two_stage_all_gather=true"],
          "moe_fsdp_use_two_stage_all_gather",
      ),
      (
          "moe_wo_fsdp_on_mlp",
          ["ici_expert_parallelism=2", "custom_mesh_and_rule=cp-as-ep", "moe_wo_fsdp_on_mlp=true"],
          "moe_wo_fsdp_on_mlp",
      ),
      ("moe_tc_combine", ["ici_expert_parallelism=2", "moe_tc_combine=true"], "moe_tc_combine"),
      (
          "ragged_sort_use_single_sparsecore",
          ["ici_expert_parallelism=2", "ragged_sort_use_single_sparsecore=true"],
          "ragged_sort_use_single_sparsecore",
      ),
      (
          "moe_fused_gmm3d_gmm_combine",
          ["ici_expert_parallelism=2", "moe_fused_gmm3d_gmm_combine=false"],
          "moe_fused_gmm3d_gmm_combine",
      ),
      (
          "moe_use_megatron_seq_aux_loss",
          ["ici_expert_parallelism=2", "moe_use_megatron_seq_aux_loss=true"],
          "moe_use_megatron_seq_aux_loss",
      ),
      ("float32_weight_sum", ["ici_expert_parallelism=2", "float32_weight_sum=false"], "float32_weight_sum"),
      ("fp8_moe", ["ici_expert_parallelism=2", "fp8_moe=true"], "fp8_moe"),
      (
          "moe_quantize_dispatch_fwd_method",
          ["ici_expert_parallelism=2", "moe_quantize_dispatch_fwd_method=rowwise"],
          "moe_quantize_dispatch_fwd_method",
      ),
      (
          "moe_pin_sparse_core_all_gathers",
          ["ici_expert_parallelism=2", "moe_pin_sparse_core_all_gathers=true"],
          "moe_pin_sparse_core_all_gathers",
      ),
      ("use_custom_sort_vjp", ["ici_expert_parallelism=2", "use_custom_sort_vjp=false"], "use_custom_sort_vjp"),
      ("merge_gating_gmm", ["ici_expert_parallelism=2", "merge_gating_gmm=true"], "merge_gating_gmm"),
  )
  def test_pyconfig_refuses_unsupported_legacy_knobs(self, overrides, pattern):
    """Verifies non-default unsupported legacy MoE knobs from pyconfig are refused by name."""
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    cfg_bad = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=qwen3.8-flash-next-mini",
            "hardware=tpu",
            "skip_jax_distributed_system=true",
        ]
        + overrides
    )
    with self.assertRaisesRegex(ValueError, pattern):
      m3_moe.validate_moe_config(cfg_bad)

  def test_pyconfig_resolved_gmm_v2_ragged_sort_ep_tp_parity(self):
    """Verifies the pyconfig-resolved gmm_v2 + ragged_sort executor matches dense on an EP=2, TP=2 mesh."""
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    cfg_run = pyconfig.initialize(
        [
            "",
            base_yml,
            "model_name=qwen3.8-flash-next-mini",
            "hardware=cpu",
            "per_device_batch_size=1",
            "ici_expert_parallelism=2",
            "ici_tensor_parallelism=2",
            "use_ragged_sort=True",
            "skip_jax_distributed_system=true",
        ]
    )
    exec_run = m3_moe.moe_from_config(cfg_run, DefaultSharding())
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(batch=4, length=4, embed=16, num_experts=4, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(77), x.shape, dtype=jnp.float32)

    def _out_and_grads(ex):
      # One jitted forward + backward per executor; eager dispatch compiles every primitive separately.
      def loss_fn(xi, gui, dni):
        out = ex.fused(xi, weights, indices, gui, dni)
        return jnp.sum(out * cot), out

      (_, out), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(x, w_gu_4d, wo)
      return out, grads

    ref_out, ref_grads = _out_and_grads(m3_moe.DENSE)
    with jax.set_mesh(mesh):
      got_out, got_grads = _out_and_grads(exec_run)
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=1e-5)


class SingleDeviceParityTest(parameterized.TestCase):
  """Tests single-device forward & backward parity across all backends, projections, and dropping modes."""

  @parameterized.named_parameters(
      ("ragged_dot_f32", "ragged_dot", jnp.float32, None, 1e-5),
      ("tokamax_f32", "tokamax", jnp.float32, 1.1, 1e-5),
      ("tokamax_bf16", "tokamax", jnp.bfloat16, None, 2e-2),
  )
  def test_separate_and_fused_3d_4d_forward_and_grad_parity(self, kind, dtype, swiglu_limit, tol):
    x, weights, indices, _ = _make_routing_inputs(batch=3, length=5, embed=16, num_experts=4, top_k=2, dtype=dtype)
    # Include sentinel -1 slot and an empty expert (expert 3 unused on row 0) to test masking & empty groups.
    indices = indices.at[0, 0, 1].set(-1)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, dtype=dtype)
    w_gu_3d = jnp.concatenate([wi_0, wi_1], axis=-1)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)

    mesh = create_mesh(devices=jax.devices()[:1])
    exec_test = m3_moe.MoEExecutor(kind=kind)
    cotangent = jax.random.normal(jax.random.key(99), x.shape, dtype=jnp.float32)

    def ref_sep_loss(x_in, w0, w1, w_out):
      out = m3_moe.DENSE(x_in, weights, indices, w0, w1, w_out, swiglu_limit=swiglu_limit)
      return jnp.sum(out.astype(jnp.float32) * cotangent)

    def test_sep_loss(x_in, w0, w1, w_out):
      out = exec_test(x_in, weights, indices, w0, w1, w_out, swiglu_limit=swiglu_limit)
      return jnp.sum(out.astype(jnp.float32) * cotangent)

    def test_fused3d_loss(x_in, w_gu, w_dn):
      out = exec_test.fused(x_in, weights, indices, w_gu, w_dn, swiglu_limit=swiglu_limit)
      return jnp.sum(out.astype(jnp.float32) * cotangent)

    def test_fused4d_loss(x_in, w_gu, w_dn):
      out = exec_test.fused(x_in, weights, indices, w_gu, w_dn, swiglu_limit=swiglu_limit)
      return jnp.sum(out.astype(jnp.float32) * cotangent)

    # Each path runs inside one jitted program: eager dispatch compiles every primitive of every backend separately.
    @jax.jit
    def forward_all(x_in, w0, w1, w_out, w_gu3, w_gu4):
      return (
          m3_moe.DENSE(x_in, weights, indices, w0, w1, w_out, swiglu_limit=swiglu_limit),
          exec_test(x_in, weights, indices, w0, w1, w_out, swiglu_limit=swiglu_limit),
          exec_test.fused(x_in, weights, indices, w_gu3, w_out, swiglu_limit=swiglu_limit),
          exec_test.fused(x_in, weights, indices, w_gu4, w_out, swiglu_limit=swiglu_limit),
      )

    @jax.jit
    def grads_all(x_in, w0, w1, w_out, w_gu3, w_gu4):
      return (
          jax.value_and_grad(ref_sep_loss, argnums=(0, 1, 2, 3))(x_in, w0, w1, w_out),
          jax.value_and_grad(test_sep_loss, argnums=(0, 1, 2, 3))(x_in, w0, w1, w_out),
          jax.value_and_grad(test_fused3d_loss, argnums=(0, 1, 2))(x_in, w_gu3, w_out),
          jax.value_and_grad(test_fused4d_loss, argnums=(0, 1, 2))(x_in, w_gu4, w_out),
      )

    with jax.set_mesh(mesh):
      ref_out, sep_out, f3d_out, f4d_out = forward_all(x, wi_0, wi_1, wo, w_gu_3d, w_gu_4d)

      np.testing.assert_allclose(sep_out, ref_out, rtol=tol, atol=tol)
      np.testing.assert_allclose(f3d_out, ref_out, rtol=tol, atol=tol)
      np.testing.assert_allclose(f4d_out, ref_out, rtol=tol, atol=tol)

      (_, ref_grads), (_, sep_grads), (_, f3d_grads), (_, f4d_grads) = grads_all(x, wi_0, wi_1, wo, w_gu_3d, w_gu_4d)

      for g_got, g_ref in zip(sep_grads, ref_grads):
        np.testing.assert_allclose(g_got, g_ref, rtol=tol, atol=tol)

      ref_gu_3d = jnp.concatenate([ref_grads[1], ref_grads[2]], axis=-1)
      ref_gu_4d = jnp.stack([ref_grads[1], ref_grads[2]], axis=2)
      np.testing.assert_allclose(f3d_grads[0], ref_grads[0], rtol=tol, atol=tol)
      np.testing.assert_allclose(f3d_grads[1], ref_gu_3d, rtol=tol, atol=tol)
      np.testing.assert_allclose(f3d_grads[2], ref_grads[3], rtol=tol, atol=tol)
      np.testing.assert_allclose(f4d_grads[0], ref_grads[0], rtol=tol, atol=tol)
      np.testing.assert_allclose(f4d_grads[1], ref_gu_4d, rtol=tol, atol=tol)
      np.testing.assert_allclose(f4d_grads[2], ref_grads[3], rtol=tol, atol=tol)

      # Perturbation negative control: swapping gate and up weights must fire clearly.
      # Reuses the compiled forward program with gate and up weights swapped.
      swapped_out = forward_all(x, wi_1, wi_0, wo, w_gu_3d, w_gu_4d)[1]
      self.assertGreater(float(jnp.max(jnp.abs(swapped_out.astype(jnp.float32) - ref_out.astype(jnp.float32)))), 1e-3)

  def test_capacity_factor_and_ragged_buffer_dropping_with_negative_controls(self):
    x, weights, _, _ = _make_routing_inputs(batch=4, length=4, embed=16, num_experts=4, top_k=2)
    # Route every token's first choice to expert 0 so capacity_factor=0.5 drops half of expert 0's traffic.
    indices = jnp.stack(
        [jnp.zeros((4, 4), dtype=jnp.int32), jnp.ones((4, 4), dtype=jnp.int32)],
        axis=-1,
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    mesh = create_mesh(devices=jax.devices()[:1])

    with jax.set_mesh(mesh):
      dropless = m3_moe.DENSE(x, weights, indices, wi_0, wi_1, wo)
      dense_cap = m3_moe.MoEExecutor("dense", capacity_factor=0.5)(x, weights, indices, wi_0, wi_1, wo)
      ragged_cap = m3_moe.MoEExecutor("ragged_dot", capacity_factor=0.5)(x, weights, indices, wi_0, wi_1, wo)
      tok_cap = m3_moe.MoEExecutor("tokamax", capacity_factor=0.5)(x, weights, indices, wi_0, wi_1, wo)

      np.testing.assert_allclose(ragged_cap, dense_cap, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(tok_cap, dense_cap, rtol=1e-5, atol=1e-5)
      # Negative control: capacity dropping must differ from dropless under skewed routing.
      self.assertGreater(float(jnp.max(jnp.abs(dense_cap - dropless))), 1e-2)

      ragged_rbf = m3_moe.MoEExecutor("ragged_dot", ragged_buffer_factor=0.25)(x, weights, indices, wi_0, wi_1, wo)
      tok_rbf = m3_moe.MoEExecutor("tokamax", ragged_buffer_factor=0.25)(x, weights, indices, wi_0, wi_1, wo)
      np.testing.assert_allclose(tok_rbf, ragged_rbf, rtol=1e-5, atol=1e-5)
      self.assertGreater(float(jnp.max(jnp.abs(tok_rbf - dropless))), 1e-2)

  @parameterized.named_parameters(
      ("ragged_dot", "ragged_dot"),
      ("tokamax", "tokamax"),
  )
  def test_grouped_matmul_unassigned_tail_rows_zeroed_in_fwd_and_bwd(self, backend):
    key = jax.random.key(314)
    k1, k2, k3 = jax.random.split(key, 3)
    m, valid_n, k, n = 16, 10, 12, 8
    group_sizes = jnp.array([4, 0, 6, 0], dtype=jnp.int32)
    lhs_valid = jax.random.normal(k1, (valid_n, k), dtype=jnp.float32)
    rhs = jax.random.normal(k2, (4, k, n), dtype=jnp.float32)
    cot_valid = jax.random.normal(k3, (valid_n, n), dtype=jnp.float32)

    lhs_padded = jnp.concatenate([lhs_valid, jnp.full((m - valid_n, k), 500.0, dtype=jnp.float32)], axis=0)
    cot_padded = jnp.concatenate([cot_valid, jnp.full((m - valid_n, n), -700.0, dtype=jnp.float32)], axis=0)

    ref_out, ref_vjp = jax.vjp(
        lambda l, r: m3_moe.grouped_matmul(l, r, group_sizes, backend="ragged_dot", is_tpu=False),
        lhs_valid,
        rhs,
    )
    ref_dlhs, ref_drhs = ref_vjp(cot_valid)

    use_tpu_path = backend == "tokamax"
    with contextlib.ExitStack() as stack:
      if use_tpu_path:

        def _fake_gmm_v2(lhs, rhs, group_sizes, *, transpose_rhs=False, preferred_element_type=None, **kw):
          del kw
          rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
          res = jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32)
          return res.astype(preferred_element_type) if preferred_element_type is not None else res

        def _fake_tgmm_v2(lhs, rhs, group_sizes, *, num_actual_groups=None, preferred_element_type=None, **kw):
          del kw
          res = jax.lax.ragged_dot_general(
              lhs,
              rhs,
              group_sizes,
              ragged_dot_dimension_numbers=jax.lax.RaggedDotDimensionNumbers(
                  dot_dimension_numbers=(((0,), (0,)), ((), ())),
                  lhs_ragged_dimensions=(0,),
                  rhs_group_dimensions=(),
              ),
              preferred_element_type=jnp.float32,
          )
          if num_actual_groups is not None:
            res = res[:num_actual_groups]
          return res.astype(preferred_element_type) if preferred_element_type is not None else res

        stack.enter_context(mock.patch.object(gmm_v2, "gmm_v2", side_effect=_fake_gmm_v2))
        stack.enter_context(mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=_fake_tgmm_v2))
      out, vjp_fn = jax.vjp(
          lambda l, r: m3_moe.grouped_matmul(
              l,
              r,
              group_sizes,
              backend="gmm_v2" if use_tpu_path else backend,
              is_tpu=use_tpu_path,
          ),
          lhs_padded,
          rhs,
      )
      dlhs, drhs = vjp_fn(cot_padded)

    np.testing.assert_allclose(out[:valid_n], ref_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(out[valid_n:]), np.zeros((m - valid_n, n), dtype=np.float32))
    np.testing.assert_allclose(dlhs[:valid_n], ref_dlhs, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(dlhs[valid_n:]), np.zeros((m - valid_n, k), dtype=np.float32))
    np.testing.assert_allclose(drhs, ref_drhs, rtol=1e-5, atol=1e-5)

    if backend == "tokamax":
      lhs_nan = jnp.concatenate([lhs_valid, jnp.full((m - valid_n, k), jnp.nan, dtype=jnp.float32)], axis=0)
      cot_nan = jnp.concatenate([cot_valid, jnp.full((m - valid_n, n), jnp.nan, dtype=jnp.float32)], axis=0)
      captured_pads = {}

      def mock_gmm(*args, **kwargs):
        lhs_arg = kwargs.get("lhs", args[0] if args else None)
        rhs_arg = kwargs.get("rhs", args[1] if len(args) > 1 else None)
        rhs_eff = rhs_arg.swapaxes(1, 2) if kwargs.get("transpose_rhs", False) else rhs_arg
        out_dtype = kwargs.get("preferred_element_type", lhs_arg.dtype)
        if "fwd_lhs_pad" not in captured_pads:
          captured_pads["fwd_lhs_pad"] = np.asarray(lhs_arg)
          return jnp.zeros((lhs_arg.shape[0], rhs_eff.shape[2]), dtype=out_dtype)
        captured_pads["bwd_grad_pad"] = np.asarray(lhs_arg)
        return jnp.zeros((lhs_arg.shape[0], rhs_eff.shape[2]), dtype=out_dtype)

      def mock_tgmm(*args, **kwargs):
        lhs_arg = kwargs.get("lhs", args[0] if args else None)
        rhs_arg = kwargs.get("rhs", args[1] if len(args) > 1 else None)
        num_groups = kwargs.get("num_actual_groups", rhs.shape[0])
        captured_pads["bwd_lhs_pad"] = np.asarray(lhs_arg)
        return jnp.zeros((num_groups, lhs_arg.shape[1], rhs_arg.shape[1]), dtype=rhs.dtype)

      with (
          mock.patch.object(gmm_v2, "gmm_v2", side_effect=mock_gmm),
          mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=mock_tgmm),
      ):
        tpu_out, tpu_vjp = jax.vjp(
            lambda l, r: m3_moe.grouped_matmul(l, r, group_sizes, backend="gmm_v2", is_tpu=True),
            lhs_nan,
            rhs,
        )
        tpu_dlhs, tpu_drhs = tpu_vjp(cot_nan)

      self.assertFalse(np.isnan(captured_pads["fwd_lhs_pad"]).any())
      self.assertFalse(np.isnan(captured_pads["bwd_lhs_pad"]).any())
      self.assertFalse(np.isnan(captured_pads["bwd_grad_pad"]).any())
      self.assertFalse(np.isnan(np.asarray(tpu_out)).any())
      self.assertFalse(np.isnan(np.asarray(tpu_dlhs)).any())
      self.assertFalse(np.isnan(np.asarray(tpu_drhs)).any())

  def test_grouped_unsharded_fused_without_active_mesh(self):
    x, weights, indices, _ = _make_routing_inputs(batch=2, length=3, embed=16, num_experts=4, top_k=2)
    indices = indices.at[0, 0, 1].set(-1)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    ref = m3_moe.grouped_unsharded_fused(
        x, weights, indices, w_gu_4d, wo, swiglu_limit=1.2, executor=m3_moe.MoEExecutor("ragged_dot"), is_tpu=False
    )
    tok = m3_moe.grouped_unsharded_fused(
        x, weights, indices, w_gu_4d, wo, swiglu_limit=1.2, executor=m3_moe.MoEExecutor("tokamax"), is_tpu=False
    )
    np.testing.assert_allclose(tok, ref, rtol=1e-5, atol=1e-5)

  def test_grouped_matmul_gmm_v2_forwards_highest_precision_in_fwd_and_bwd(self):
    lhs = jax.random.normal(jax.random.key(61), (8, 16), dtype=jnp.bfloat16)
    rhs = jax.random.normal(jax.random.key(62), (2, 16, 12), dtype=jnp.bfloat16)
    group_sizes = jnp.array([4, 4], dtype=jnp.int32)
    cotangent = jax.random.normal(jax.random.key(63), (8, 12), dtype=jnp.bfloat16)
    seen_tgmm_prec: list[jax.lax.Precision] = []
    seen_ctx_fp32: list[bool] = []

    def fake_gmm_v2(
        *,
        lhs,
        rhs,
        group_sizes,
        rhs_scale,
        preferred_element_type,
        maybe_quantize_lhs,
        tile_info=None,
        transpose_rhs=False,
    ):
      del rhs_scale, tile_info, maybe_quantize_lhs
      rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
          preferred_element_type
      )

    def fake_tgmm_v2(
        *, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type, tile_info=None
    ):
      del rhs_scale, tile_info
      seen_tgmm_prec.append(precision)
      _, vjp_fn = jax.vjp(
          lambda r_w: jax.lax.ragged_dot(lhs, r_w, group_sizes, preferred_element_type=jnp.float32),
          jnp.zeros((num_actual_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
      )
      (drhs,) = vjp_fn(rhs.astype(jnp.float32))
      return drhs.astype(preferred_element_type)

    orig_ctx = m3_kernels._pallas_matmul_precision_context  # pylint: disable=protected-access

    def spy_ctx(dtype, *, force_fp32=False):
      seen_ctx_fp32.append(bool(force_fp32))
      return orig_ctx(dtype, force_fp32=force_fp32)

    with (
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fake_gmm_v2),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=fake_tgmm_v2),
        mock.patch.object(m3_kernels, "_tpu_generation_at_least", return_value=True),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(m3_kernels, "_pallas_matmul_precision_context", side_effect=spy_ctx),
    ):
      jax.value_and_grad(
          lambda l, r: jnp.sum(
              m3_moe.grouped_matmul(l, r, group_sizes, backend="gmm_v2", is_tpu=True, precision=jax.lax.Precision.HIGHEST)
              * cotangent
          ),
          argnums=(0, 1),
      )(lhs, rhs)
      self.assertEqual(seen_tgmm_prec, [jax.lax.Precision.HIGHEST])
      self.assertEqual(seen_ctx_fp32, [True, True])
      seen_tgmm_prec.clear()
      seen_ctx_fp32.clear()
      jax.value_and_grad(
          lambda l, r: jnp.sum(
              m3_moe.grouped_matmul(l, r, group_sizes, backend="gmm_v2", is_tpu=True, precision=jax.lax.Precision.DEFAULT)
              * cotangent
          ),
          argnums=(0, 1),
      )(lhs, rhs)
      self.assertEqual(seen_tgmm_prec, [jax.lax.Precision.DEFAULT])
      self.assertEqual(seen_ctx_fp32, [False, False])

  def test_grouped_matmul_gmm_v2_uses_upstream_tokamax_and_falls_back_on_import_error(self):
    lhs = jax.random.normal(jax.random.key(71), (8, 16), dtype=jnp.bfloat16)
    rhs = jax.random.normal(jax.random.key(72), (2, 16, 12), dtype=jnp.bfloat16)
    group_sizes = jnp.array([4, 4], dtype=jnp.int32)
    cotangent = jax.random.normal(jax.random.key(73), (8, 12), dtype=jnp.bfloat16)

    loaded_gmm, loaded_tgmm = m3_moe._load_gmm_v2_backends()  # pylint: disable=protected-access
    self.assertIs(loaded_gmm, gmm_v2)
    self.assertIs(loaded_tgmm, tgmm_v2)

    # pylint: disable=g-import-not-at-top,import-outside-toplevel
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as fork_gmm_v2
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as fork_tgmm_v2
    # pylint: enable=g-import-not-at-top,import-outside-toplevel

    fork_calls = {"gmm": 0, "tgmm": 0}

    def fake_fork_gmm_v2(
        *,
        lhs,
        rhs,
        group_sizes,
        rhs_scale,
        preferred_element_type,
        maybe_quantize_lhs,
        tile_info=None,
        transpose_rhs=False,
    ):
      del rhs_scale, maybe_quantize_lhs
      fork_calls["gmm"] += 1
      self.assertIsNone(tile_info)
      rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
          preferred_element_type
      )

    def fake_fork_tgmm_v2(
        *, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type, tile_info=None
    ):
      del rhs_scale, precision
      fork_calls["tgmm"] += 1
      self.assertIsNone(tile_info)
      _, vjp_fn = jax.vjp(
          lambda r_w: jax.lax.ragged_dot(lhs, r_w, group_sizes, preferred_element_type=jnp.float32),
          jnp.zeros((num_groups := num_actual_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
      )
      del num_groups
      (drhs,) = vjp_fn(rhs.astype(jnp.float32))
      return drhs.astype(preferred_element_type)

    with (
        mock.patch.dict(
            sys.modules,
            {
                "tokamax._src.ops.gmm_v2": None,
                "tokamax._src.ops.gmm_v2.gmm_v2": None,
                "tokamax._src.ops.gmm_v2.tgmm_v2": None,
            },
        ),
        mock.patch.object(fork_gmm_v2, "gmm_v2", side_effect=fake_fork_gmm_v2),
        mock.patch.object(fork_tgmm_v2, "tgmm_v2", side_effect=fake_fork_tgmm_v2),
    ):
      fb_gmm, fb_tgmm = m3_moe._load_gmm_v2_backends()  # pylint: disable=protected-access
      self.assertIs(fb_gmm, fork_gmm_v2)
      self.assertIs(fb_tgmm, fork_tgmm_v2)

      out, grads = jax.value_and_grad(
          lambda l, r: jnp.sum(m3_moe.grouped_matmul(l, r, group_sizes, backend="gmm_v2", is_tpu=True) * cotangent),
          argnums=(0, 1),
      )(lhs, rhs)
    self.assertEqual(fork_calls, {"gmm": 2, "tgmm": 1})
    self.assertTrue(bool(jnp.isfinite(out)))
    self.assertEqual(grads[0].shape, lhs.shape)
    self.assertEqual(grads[1].shape, rhs.shape)


def _ep_rbf_drop_indices(
    indices: jax.Array,
    *,
    num_experts: int,
    dp_groups: int,
    ep_size: int,
    capacity_factor: float,
    ragged_buffer_factor: float,
) -> jax.Array:
  """Deterministic host reference for EP > 1 `ragged_buffer_factor` receive-buffer truncation."""
  e_loc = num_experts // ep_size
  idx_np = np.asarray(indices, dtype=np.int32).copy()
  b_dp = idx_np.shape[0] // dp_groups
  b_loc = b_dp // ep_size
  s_len, top_k = idx_np.shape[1], idx_np.shape[2]
  num_slots = b_loc * s_len * top_k
  rbf_cap = max(1, int(np.ceil(num_slots * ragged_buffer_factor)))
  if capacity_factor > 0:
    expert_cap = max(1, int(np.ceil((num_slots / e_loc) * capacity_factor)))
    rbf_cap = min(rbf_cap, e_loc * expert_cap)
  for g in range(dp_groups):
    grp = idx_np[g * b_dp : (g + 1) * b_dp].reshape(ep_size, num_slots)
    counts = np.zeros((ep_size, num_experts), dtype=np.int32)
    for src in range(ep_size):
      valid = grp[src][(grp[src] >= 0) & (grp[src] < num_experts)]
      counts[src] = np.bincount(valid, minlength=num_experts)
    allowed = np.zeros_like(counts)
    for dst in range(ep_size):
      rem = rbf_cap
      for src in range(ep_size):
        for le in range(e_loc):
          exp_id = dst * e_loc + le
          take = min(int(counts[src, exp_id]), rem)
          allowed[src, exp_id] = take
          rem -= take
    seen = np.zeros_like(counts)
    for src in range(ep_size):
      for pos in range(num_slots):
        slot_e = int(grp[src, pos])
        if 0 <= slot_e < num_experts:
          if seen[src, slot_e] >= allowed[src, slot_e]:
            grp[src, pos] = -1
          seen[src, slot_e] += 1
    idx_np[g * b_dp : (g + 1) * b_dp] = grp.reshape(b_dp, s_len, top_k)
  return jnp.asarray(idx_np, dtype=indices.dtype)


class MultiDeviceEPAndTPTest(parameterized.TestCase):
  """Verifies multi-device `(FSDP >= 1, EP > 1, TP > 1)` parity, HLO collectives, and `ScannedLayers`."""

  def _ep_tp_layouts(self) -> list[dict[str, int]]:
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices for EP > 1 and TP > 1; got {n}.")
    if n >= 8:
      return [
          {"fsdp": 2, "expert": 2, "tensor": 2},
          {"fsdp": 1, "expert": 4, "tensor": 2},
      ]
    return [{"fsdp": 1, "expert": 2, "tensor": 2}]

  def _assert_ep_tp_layout(
      self,
      ici: dict[str, int],
      *,
      kind: str,
      capacity_factor: float,
      ragged_buffer_factor: float,
      sharding: DefaultSharding,
      tensors: tuple[jax.Array, ...],
      ref_exec: m3_moe.MoEExecutor,
  ) -> None:
    """Checks forward/backward parity and lowered HLO collectives on one `ici` mesh."""
    x, weights, indices, cotangent, wi_0, wi_1, wo, w_gu_3d, w_gu_4d = tensors
    dp_groups = ici["fsdp"]
    ep_size = ici["expert"]

    if ragged_buffer_factor > 0 and ep_size > 1:
      ref_indices = _ep_rbf_drop_indices(
          indices,
          num_experts=wi_0.shape[0],
          dp_groups=dp_groups,
          ep_size=ep_size,
          capacity_factor=capacity_factor,
          ragged_buffer_factor=ragged_buffer_factor,
      )
      eff_ref_exec = m3_moe.MoEExecutor("ragged_dot", capacity_factor=capacity_factor)
    else:
      ref_indices = indices
      eff_ref_exec = ref_exec

    def dp_ref_step(x_in, w0, w1, w_out):
      b_dp = x_in.shape[0] // dp_groups
      chunks = [
          eff_ref_exec(
              x_in[g * b_dp : (g + 1) * b_dp],
              weights[g * b_dp : (g + 1) * b_dp],
              ref_indices[g * b_dp : (g + 1) * b_dp],
              w0,
              w1,
              w_out,
          )
          for g in range(dp_groups)
      ]
      y = jnp.concatenate(chunks, axis=0)
      return jnp.sum(y * cotangent), y

    (_, ref_out), ref_sep_grads = jax.jit(jax.value_and_grad(dp_ref_step, argnums=(0, 1, 2, 3), has_aux=True))(
        x, wi_0, wi_1, wo
    )
    mesh = create_mesh(ici=ici, devices=jax.devices()[: (ici["fsdp"] * ici["expert"] * ici["tensor"])])
    exec_dist = m3_moe.MoEExecutor(
        kind=kind,
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        capacity_factor=capacity_factor if capacity_factor > 0 else -1.0,
        ragged_buffer_factor=ragged_buffer_factor if ragged_buffer_factor > 0 else -1.0,
    )
    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      w0_s = NamedSharding(mesh, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh, sharding("wo", ("experts", "expert_mlp", "expert_embed")))
      gu3_s = NamedSharding(mesh, sharding("gate_up", ("experts", "expert_embed", None)))
      gu4_s = NamedSharding(mesh, sharding("gate_up_4d", ("experts", "expert_embed", None, "expert_mlp")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(indices, rk_s)
      cot_d = jax.device_put(cotangent, tok_s)
      wi0_d = jax.device_put(wi_0, w0_s)
      wi1_d = jax.device_put(wi_1, w0_s)
      wo_d = jax.device_put(wo, wo_s)
      gu3_d = jax.device_put(w_gu_3d, gu3_s)
      gu4_d = jax.device_put(w_gu_4d, gu4_s)

      @jax.jit
      def sep_step(x_in, w0, w1, w_out):
        y = exec_dist(x_in, w_d, idx_d, w0, w1, w_out)
        return jnp.sum(y * cot_d), y

      # Compile each distributed step once and reuse the executable for both the parity run and the HLO checks.
      sep_compiled = (
          jax.jit(jax.value_and_grad(sep_step, argnums=(0, 1, 2, 3), has_aux=True))
          .lower(x_d, wi0_d, wi1_d, wo_d)
          .compile()
      )
      (_, dist_out), dist_grads = sep_compiled(x_d, wi0_d, wi1_d, wo_d)

      np.testing.assert_allclose(np.asarray(dist_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for g_got, g_ref in zip(dist_grads, ref_sep_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

      if ici["tensor"] > 1:
        with self.assertRaises(ValueError):
          exec_dist.fused(x_d, w_d, idx_d, gu3_d, wo_d)
      else:
        _, f3_grads = jax.jit(
            jax.value_and_grad(
                lambda x_in, gu, dn: jnp.sum(exec_dist.fused(x_in, w_d, idx_d, gu, dn) * cot_d),
                argnums=(0, 1, 2),
            )
        )(x_d, gu3_d, wo_d)
        np.testing.assert_allclose(
            np.asarray(f3_grads[1]),
            np.asarray(jnp.concatenate([ref_sep_grads[1], ref_sep_grads[2]], axis=-1)),
            rtol=1e-4,
            atol=1e-4,
        )

      f4_compiled = (
          jax.jit(
              jax.value_and_grad(
                  lambda x_in, gu, dn: jnp.sum(exec_dist.fused(x_in, w_d, idx_d, gu, dn) * cot_d),
                  argnums=(0, 1, 2),
              )
          )
          .lower(x_d, gu4_d, wo_d)
          .compile()
      )
      _, f4_grads = f4_compiled(x_d, gu4_d, wo_d)
      np.testing.assert_allclose(
          np.asarray(f4_grads[1]),
          np.asarray(jnp.stack([ref_sep_grads[1], ref_sep_grads[2]], axis=2)),
          rtol=1e-4,
          atol=1e-4,
      )

      hlo = sep_compiled.as_text()
      full_expert_ag = [
          ln for ln in hlo.splitlines() if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[8,[0-9,]+\]", ln)
      ]
      self.assertEmpty(
          full_expert_ag,
          msg=f"Found forbidden full-expert weight all-gather on EP={ep_size}: {full_expert_ag}",
      )
      if ici["fsdp"] == 1:
        any_float_ag = [
            ln for ln in hlo.splitlines() if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[[0-9,]+\]", ln)
        ]
        self.assertEmpty(any_float_ag, msg=f"Expected zero float all-gather when fsdp=1; got {any_float_ag}")

      hlo_f4 = f4_compiled.as_text()
      full_expert_ag_f4 = [
          ln for ln in hlo_f4.splitlines() if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[8,[0-9,]+\]", ln)
      ]
      self.assertEmpty(
          full_expert_ag_f4,
          msg=f"Found forbidden 4D fused full-expert weight all-gather on EP={ep_size}: {full_expert_ag_f4}",
      )

      # Positive control: prove .compile().as_text() DOES match all-gather when a weight has P(None, ...):
      replicated_s = NamedSharding(mesh, P("expert", None, None))
      hlo_pos = jax.jit(lambda v: jax.lax.with_sharding_constraint(v, replicated_s)).lower(wi0_d).compile().as_text()
      if ici["tensor"] > 1:
        self.assertRegex(
            hlo_pos,
            _ALL_GATHER_OP_RE,
            msg=f"Positive control failed: expected all-gather(-start) in compile().as_text(); got: {hlo_pos}",
        )

  @parameterized.named_parameters(
      ("tokamax_dropless", "tokamax", -1.0, -1.0),
      ("tokamax_capacity", "tokamax", 0.75, -1.0),
      ("tokamax_rbf", "tokamax", -1.0, 0.75),
  )
  def test_ep_and_tp_forward_and_all_leaf_grad_parity_and_zero_expert_all_gather(
      self, kind, capacity_factor, ragged_buffer_factor
  ):
    sharding = DefaultSharding()
    x, weights, indices, _ = _make_routing_inputs(batch=8, length=4, embed=16, num_experts=8, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=16)
    w_gu_3d = jnp.concatenate([wi_0, wi_1], axis=-1)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cotangent = jax.random.normal(jax.random.key(77), x.shape, dtype=jnp.float32)

    ref_exec = m3_moe.MoEExecutor(
        "ragged_dot",
        capacity_factor=capacity_factor,
        ragged_buffer_factor=ragged_buffer_factor,
    )

    tensors = (x, weights, indices, cotangent, wi_0, wi_1, wo, w_gu_3d, w_gu_4d)
    for ici in self._ep_tp_layouts():
      self._assert_ep_tp_layout(
          ici,
          kind=kind,
          capacity_factor=capacity_factor,
          ragged_buffer_factor=ragged_buffer_factor,
          sharding=sharding,
          tensors=tensors,
          ref_exec=ref_exec,
      )
      if ragged_buffer_factor > 0:
        # Skew all slots to expert 0 & 1 (rank 0) so destination buffer overflows and must drop tokens.
        skew_idx = jnp.broadcast_to(jnp.array([0, 1], dtype=indices.dtype), indices.shape)
        skew_tensors = (x, weights, skew_idx, cotangent, wi_0, wi_1, wo, w_gu_3d, w_gu_4d)
        self._assert_ep_tp_layout(
            ici,
            kind=kind,
            capacity_factor=capacity_factor,
            ragged_buffer_factor=ragged_buffer_factor,
            sharding=sharding,
            tensors=skew_tensors,
            ref_exec=ref_exec,
        )
        mesh = create_mesh(ici=ici, devices=jax.devices()[: (ici["fsdp"] * ici["expert"] * ici["tensor"])])
        with jax.set_mesh(mesh):
          rbf_exec = m3_moe.MoEExecutor(
              kind=kind,
              batch=("data", "fsdp", "expert"),
              experts="expert",
              mlp="tensor",
              ragged_buffer_factor=ragged_buffer_factor,
          )
          rbf_out = jax.jit(rbf_exec)(x, weights, skew_idx, wi_0, wi_1, wo)
          dropless_out = jax.jit(m3_moe.DENSE)(x, weights, skew_idx, wi_0, wi_1, wo)
        self.assertGreater(float(jnp.max(jnp.abs(rbf_out - dropless_out))), 1e-2)

  def test_scan_layers_preserve_paths_and_match_unscanned_under_ep_and_tp(self):
    ici = self._ep_tp_layouts()[0]
    mesh = create_mesh(ici=ici, devices=jax.devices()[: (ici["fsdp"] * ici["expert"] * ici["tensor"])])
    sharding = DefaultSharding()
    cfg_dist = SimpleNamespace(
        sparse_matmul=True,
        use_tokamax_gmm=True,
    )
    cfg_ref = SimpleNamespace(sparse_matmul=False)
    x = jax.random.normal(jax.random.key(12), (8, 4, 16), dtype=jnp.float32)
    cotangent = jax.random.normal(jax.random.key(13), (8, 4, 16), dtype=jnp.float32)

    with jax.set_mesh(mesh):
      unscanned_ref = nnx.Sequential(
          _ToyMoELayer(8, 16, 16, cfg_ref, sharding, rngs=nnx.Rngs(1)),
          _ToyMoELayer(8, 16, 16, cfg_ref, sharding, rngs=nnx.Rngs(2)),
      )
      unscanned_dist = nnx.Sequential(
          _ToyMoELayer(8, 16, 16, cfg_dist, sharding, rngs=nnx.Rngs(1)),
          _ToyMoELayer(8, 16, 16, cfg_dist, sharding, rngs=nnx.Rngs(2)),
      )
      scanned_dist = m3_scan.scan_layers(unscanned_dist, param_scan_axis=0)
      paths_before_jit = {path for path, _ in nnx.to_flat_state(nnx.state(scanned_dist, nnx.Param))}

      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      x_d = jax.device_put(x, tok_s)
      cot_d = jax.device_put(cotangent, tok_s)

      ref_loss, ref_grads = nnx.jit(nnx.value_and_grad(lambda m, inp: jnp.sum(m(inp) * cot_d)))(unscanned_ref, x_d)
      scan_loss, scan_grads = nnx.jit(nnx.value_and_grad(lambda m, inp: jnp.sum(m(inp) * cot_d)))(scanned_dist, x_d)
      paths_after_jit = {path for path, _ in nnx.to_flat_state(nnx.state(scanned_dist, nnx.Param))}
      self.assertEqual(paths_before_jit, paths_after_jit)

      np.testing.assert_allclose(float(scan_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
      scan_grad_map = {p: v.get_value() for p, v in nnx.to_flat_state(scan_grads)}
      for p_ref, v_ref in nnx.to_flat_state(ref_grads):
        self.assertEqual(p_ref[0], "layers")
        layer_idx = p_ref[1]
        tail = p_ref[2:]
        self.assertIn(tail, scan_grad_map)
        np.testing.assert_allclose(
            np.asarray(jnp.take(scan_grad_map[tail], layer_idx, axis=0)),
            np.asarray(v_ref.get_value()),
            rtol=1e-4,
            atol=1e-4,
        )

  def test_explicit_mesh_ep_tp_forward_and_grad_parity(self):
    ici = self._ep_tp_layouts()[0]
    dev_count = ici["fsdp"] * ici["expert"] * ici["tensor"]
    mesh_exp = create_mesh(ici=ici, devices=jax.devices()[:dev_count], explicit=True)
    sharding = DefaultSharding()
    x, weights, indices, _ = _make_routing_inputs(batch=8, length=4, embed=16, num_experts=8, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=16)
    cotangent = jax.random.normal(jax.random.key(88), x.shape, dtype=jnp.float32)

    ref_exec = m3_moe.MoEExecutor("ragged_dot")
    (_, ref_out), ref_grads = jax.jit(
        jax.value_and_grad(
            lambda x_in, w0, w1, w_out: (
                jnp.sum(ref_exec(x_in, weights, indices, w0, w1, w_out) * cotangent),
                ref_exec(x_in, weights, indices, w0, w1, w_out),
            ),
            argnums=(0, 1, 2, 3),
            has_aux=True,
        )
    )(x, wi_0, wi_1, wo)

    with jax.set_mesh(mesh_exp):
      cfg = SimpleNamespace(num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
      exec_exp = m3_moe.moe_from_config(cfg, sharding)
      self.assertEqual(exec_exp.kind, "gmm_v2")
      tok_s = NamedSharding(mesh_exp, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      w0_s = NamedSharding(mesh_exp, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh_exp, sharding("wo", ("experts", "expert_mlp", "expert_embed")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, tok_s)
      idx_d = jax.device_put(indices, tok_s)
      cot_d = jax.device_put(cotangent, tok_s)
      wi0_d = jax.device_put(wi_0, w0_s)
      wi1_d = jax.device_put(wi_1, w0_s)
      wo_d = jax.device_put(wo, wo_s)

      (_, exp_out), exp_grads = jax.jit(
          jax.value_and_grad(
              lambda x_in, w0, w1, w_out: (
                  jnp.sum(exec_exp(x_in, w_d, idx_d, w0, w1, w_out) * cot_d),
                  exec_exp(x_in, w_d, idx_d, w0, w1, w_out),
              ),
              argnums=(0, 1, 2, 3),
              has_aux=True,
          )
      )(x_d, wi0_d, wi1_d, wo_d)

      np.testing.assert_allclose(np.asarray(exp_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for g_got, g_ref in zip(exp_grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

  def test_sequence_sharding_preserved_on_context_mesh_and_noop_when_disabled(self):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")

    sharding = DefaultSharding()
    x, weights, indices, _ = _make_routing_inputs(batch=4, length=6, embed=16, num_experts=4, top_k=2, seed=71)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, seed=72)
    cotangent = jax.random.normal(jax.random.key(73), x.shape, dtype=jnp.float32)

    ref_out = m3_moe.DENSE(x, weights, indices, wi_0, wi_1, wo)
    _, ref_grads = jax.jit(
        jax.value_and_grad(
            lambda x_in, w0, w1, w_out: jnp.sum(m3_moe.DENSE(x_in, weights, indices, w0, w1, w_out) * cotangent),
            argnums=(0, 1, 2, 3),
        )
    )(x, wi_0, wi_1, wo)

    def _seq_all_gathers(hlo_text: str) -> list[str]:
      found = []
      for line in hlo_text.splitlines():
        if "=" not in line:
          continue
        rhs = line.split("=", 1)[1]
        # Exclude expert weight gathers (`f32[2,16,12]` on `wi_0`/`wi_1` `expert_embed` over `context`).
        if _ALL_GATHER_OP_RE.search(rhs) and "dimensions={1}" in rhs and "f32[2,16,12]" not in rhs:
          found.append(line.strip())
      return found

    mesh_auto = create_mesh(ici={"context": 2, "expert": 2}, devices=jax.devices()[:4])
    with jax.set_mesh(mesh_auto):
      cfg = SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=True)
      exec_ctx = m3_moe.moe_from_config(cfg, sharding)
      self.assertEqual(exec_ctx.length, "context")
      tok_s = NamedSharding(mesh_auto, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      w0_s = NamedSharding(mesh_auto, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh_auto, sharding("wo", ("experts", "expert_mlp", "expert_embed")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, tok_s)
      idx_d = jax.device_put(indices, tok_s)
      cot_d = jax.device_put(cotangent, tok_s)
      wi0_d = jax.device_put(wi_0, w0_s)
      wi1_d = jax.device_put(wi_1, w0_s)
      wo_d = jax.device_put(wo, wo_s)

      fwd_ctx = jax.jit(lambda x_in, w_in, i_in: exec_ctx(x_in, w_in, i_in, wi0_d, wi1_d, wo_d))
      hlo_ctx = fwd_ctx.lower(x_d, w_d, idx_d).compile().as_text()
      self.assertEmpty(_seq_all_gathers(hlo_ctx))

      # Positive control: dropping `length` forces sequence `all-gather`s along `dimensions={1}`.
      exec_no_len = dataclasses.replace(exec_ctx, length=None)
      fwd_no_len = jax.jit(lambda x_in, w_in, i_in: exec_no_len(x_in, w_in, i_in, wi0_d, wi1_d, wo_d))
      hlo_no_len = fwd_no_len.lower(x_d, w_d, idx_d).compile().as_text()
      self.assertGreaterEqual(len(_seq_all_gathers(hlo_no_len)), 3)

      (_, got_out), got_grads = jax.jit(
          jax.value_and_grad(
              lambda x_in, w0, w1, w_out: (
                  jnp.sum(exec_ctx(x_in, w_d, idx_d, w0, w1, w_out) * cot_d),
                  exec_ctx(x_in, w_d, idx_d, w0, w1, w_out),
              ),
              argnums=(0, 1, 2, 3),
              has_aux=True,
          )
      )(x_d, wi0_d, wi1_d, wo_d)
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for g_got, g_ref in zip(got_grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

      # Single-step `length == 1` inputs cleanly fall back to unsharded sequence axis without error.
      x1, w1, i1 = x[:, :1, :], weights[:, :1, :], indices[:, :1, :]
      ref_out_1 = m3_moe.DENSE(x1, w1, i1, wi_0, wi_1, wo)
      got_out_1 = jax.jit(lambda a, b, c: exec_ctx(a, b, c, wi0_d, wi1_d, wo_d))(
          jax.device_put(x1, NamedSharding(mesh_auto, P("expert", None, None))),
          jax.device_put(w1, NamedSharding(mesh_auto, P("expert", None, None))),
          jax.device_put(i1, NamedSharding(mesh_auto, P("expert", None, None))),
      )
      np.testing.assert_allclose(np.asarray(got_out_1), np.asarray(ref_out_1), rtol=1e-4, atol=1e-4)

    # Explicit mesh preserves `P('expert', 'context', None)` on output without resharding to `None`.
    dev_grid = np.asarray(jax.devices()[:4]).reshape(2, 2)
    mesh_exp = jax.sharding.Mesh(
        dev_grid,
        ("expert", "context"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    with jax.set_mesh(mesh_exp):
      exec_exp = m3_moe.MoEExecutor("gmm_v2", batch="expert", experts="expert", length="context")
      tok_exp = NamedSharding(mesh_exp, P("expert", "context", None))
      w_exp = NamedSharding(mesh_exp, P("expert", None, None))
      out_exp = jax.jit(
          lambda a, b, c, p0, p1, p2: (
              self.assertEqual(
                  jax.typeof(exec_exp(a, b, c, p0, p1, p2)).sharding.spec,
                  P("expert", "context", None),
              )
              or exec_exp(a, b, c, p0, p1, p2)
          )
      )(
          jax.device_put(x, tok_exp),
          jax.device_put(weights, tok_exp),
          jax.device_put(indices, tok_exp),
          jax.device_put(wi_0, w_exp),
          jax.device_put(wi_1, w_exp),
          jax.device_put(wo, w_exp),
      )
      np.testing.assert_allclose(np.asarray(out_exp), np.asarray(ref_out), rtol=1e-4, atol=1e-4)

    # Default-off check: when `context == 1`, HLO with `length="context"` matches `length=None`.
    mesh_no_ctx = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])
    with jax.set_mesh(mesh_no_ctx):
      tok_nc = NamedSharding(mesh_no_ctx, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      w_nc = NamedSharding(mesh_no_ctx, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_nc = NamedSharding(mesh_no_ctx, sharding("wo", ("experts", "expert_mlp", "expert_embed")))
      x_nc, w_nc_in, i_nc = jax.device_put(x, tok_nc), jax.device_put(weights, tok_nc), jax.device_put(indices, tok_nc)
      wi0_nc, wi1_nc, wo_nc_in = jax.device_put(wi_0, w_nc), jax.device_put(wi_1, w_nc), jax.device_put(wo, wo_nc)
      e_with = m3_moe.MoEExecutor("tokamax", batch=("fsdp", "expert"), experts="expert", length="context")
      e_without = m3_moe.MoEExecutor("tokamax", batch=("fsdp", "expert"), experts="expert", length=None)
      h_with = (
          jax.jit(lambda a, b, c: e_with(a, b, c, wi0_nc, wi1_nc, wo_nc_in))
          .lower(x_nc, w_nc_in, i_nc)
          .compile()
          .as_text()
      )
      h_without = (
          jax.jit(lambda a, b, c: e_without(a, b, c, wi0_nc, wi1_nc, wo_nc_in))
          .lower(x_nc, w_nc_in, i_nc)
          .compile()
          .as_text()
      )

      def _strip_hlo_debug_locs(hlo_str: str) -> str:
        body_starts = [pos for pos in (hlo_str.find("\n%"), hlo_str.find("\nENTRY ")) if pos >= 0]
        body = hlo_str[min(body_starts) + 1 :] if body_starts else hlo_str
        return re.sub(r" stack_frame_id=\d+", "", body)

      norm_with = _strip_hlo_debug_locs(h_with)
      norm_without = _strip_hlo_debug_locs(h_without)
      self.assertGreater(len(norm_with), 1000)
      self.assertEqual(norm_with, norm_without)


class MockedTPULoweringContractTest(parameterized.TestCase):
  """Exercises TPU-only `ragged_all_to_all`, `gmm_v2`/`tgmm_v2`, and `a2a_ragged_sort` branches on CPU."""

  def test_tpu_tokamax_v2_ragged_sort_and_ragged_all_to_all_call_contracts(self):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    sharding = DefaultSharding()

    x, weights, indices, _ = _make_routing_inputs(batch=4, length=4, embed=16, num_experts=4, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    cotangent = jax.random.normal(jax.random.key(55), x.shape, dtype=jnp.float32)

    calls = {"gmm_shapes": [], "tgmm_shapes": [], "sort": 0, "unsort": 0, "ra2a": 0}

    def fake_gmm_v2(
        *,
        lhs,
        rhs,
        group_sizes,
        rhs_scale,
        preferred_element_type,
        maybe_quantize_lhs,
        tile_info=None,
        transpose_rhs=False,
    ):
      del rhs_scale
      self.assertIsNone(tile_info)
      self.assertFalse(maybe_quantize_lhs)
      rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      self.assertEqual(lhs.shape[0] % 256, 0)
      self.assertEqual(lhs.shape[1] % 128, 0)
      self.assertEqual(rhs_eff.shape[2] % 128, 0)
      calls["gmm_shapes"].append((lhs.shape, rhs_eff.shape))
      return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
          preferred_element_type
      )

    def fake_tgmm_v2(
        *, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type, tile_info=None
    ):
      del rhs_scale, precision
      self.assertIsNone(tile_info)
      self.assertEqual(lhs.shape[0] % 256, 0)
      self.assertEqual(lhs.shape[1] % 128, 0)
      self.assertEqual(rhs.shape[1] % 128, 0)
      calls["tgmm_shapes"].append((lhs.shape, rhs.shape, num_actual_groups))
      _, vjp_fn = jax.vjp(
          lambda r_w: jax.lax.ragged_dot(lhs, r_w, group_sizes, preferred_element_type=jnp.float32),
          jnp.zeros((num_actual_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
      )
      (drhs,) = vjp_fn(rhs.astype(jnp.float32))
      return drhs.astype(preferred_element_type)

    def fake_sort(operand, indices_perm, num_valid=None):
      calls["sort"] += 1
      out = m3_moe._permute_rows(operand, indices_perm)  # pylint: disable=protected-access
      if num_valid is not None:
        out = jnp.where((jnp.arange(operand.shape[0], dtype=jnp.int32) < num_valid)[:, None], out, 0)
      return out

    def fake_unsort(operand, inv_perm, num_valid=None):
      calls["unsort"] += 1
      out = m3_moe._permute_rows(operand, inv_perm)  # pylint: disable=protected-access
      if num_valid is not None:
        out = jnp.where((jnp.arange(operand.shape[0], dtype=jnp.int32) < num_valid)[:, None], out, 0)
      return out

    def fake_ra2a(operand, output, in_off, send_sz, out_off, recv_sz, *, axis_name):
      calls["ra2a"] += 1
      return _cpu_ragged_all_to_all_ref(operand, output, in_off, send_sz, out_off, recv_sz, axis_name=axis_name)

    def _ref_loss(x_in, w0, w1, w_out):
      out = m3_moe.DENSE(x_in, weights, indices, w0, w1, w_out)
      return jnp.sum(out * cotangent), out

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        x, wi_0, wi_1, wo
    )

    exec_tpu = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        use_ragged_sort=True,
    )

    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=True),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fake_gmm_v2),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=fake_tgmm_v2),
        mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=fake_sort),
        mock.patch.object(ragged_sort, "a2a_ragged_unsort", side_effect=fake_unsort),
        mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=fake_ra2a),
        jax.set_mesh(mesh),
    ):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      w0_s = NamedSharding(mesh, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh, sharding("wo", ("experts", "expert_mlp", "expert_embed")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(indices, rk_s)
      cot_d = jax.device_put(cotangent, tok_s)
      wi0_d = jax.device_put(wi_0, w0_s)
      wi1_d = jax.device_put(wi_1, w0_s)
      wo_d = jax.device_put(wo, wo_s)

      def _exec_loss(x_in, w0, w1, w_out):
        y = exec_tpu(x_in, w_d, idx_d, w0, w1, w_out)
        return jnp.sum(y * cot_d), y

      (out, out_val), grads = jax.jit(jax.value_and_grad(_exec_loss, argnums=(0, 1, 2, 3), has_aux=True))(
          x_d, wi0_d, wi1_d, wo_d
      )

      self.assertTrue(jnp.isfinite(out))
      np.testing.assert_allclose(np.asarray(out_val), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for g_got, g_ref in zip(grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

    self.assertGreaterEqual(len(calls["gmm_shapes"]), 6)
    self.assertEqual(len(calls["tgmm_shapes"]), 3)
    # Fused value_and_grad traces the forward pass once (1 sort, 1 unsort, 2 ra2a); backward transposes them in JAX AD.
    self.assertGreaterEqual(calls["sort"], 1)
    self.assertGreaterEqual(calls["unsort"], 1)
    self.assertGreaterEqual(calls["ra2a"], 2)

    # Verify backend="tokamax" dispatches to tokamax.ragged_dot even when jax.default_backend() == "cpu" (AOT).
    import tokamax  # pylint: disable=import-outside-toplevel

    tok_calls = []

    def fake_tok_ragged_dot(*, lhs, rhs, group_sizes, preferred_element_type, precision, implementation):
      tok_calls.append(implementation)
      del precision
      gs = jnp.asarray(group_sizes, dtype=jnp.int32)
      return jax.lax.ragged_dot(lhs, rhs, gs, preferred_element_type=jnp.float32).astype(preferred_element_type)

    with (
        mock.patch.object(tokamax, "ragged_dot", side_effect=fake_tok_ragged_dot),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=AssertionError("tokamax must not fall back to gmm_v2")),
    ):
      lhs_t = jnp.ones((8, 16), dtype=jnp.bfloat16)
      rhs_t = jnp.ones((2, 16, 16), dtype=jnp.bfloat16)
      gs_t = jnp.array([4, 4], dtype=jnp.int32)
      got_tok = m3_moe.grouped_matmul(lhs_t, rhs_t, gs_t, backend="tokamax", is_tpu=True)
    self.assertEqual(got_tok.shape, (8, 16))
    self.assertEqual(tok_calls, ["mosaic"])

  def test_tpu_f32_matmul_precision_and_ep1_tp_f32_down_combine(self):
    if jax.device_count() < 2:
      self.skipTest("Requires >= 2 JAX devices.")
    mesh = create_mesh(ici={"data": 1, "fsdp": 1, "expert": 1, "tensor": 2}, devices=jax.devices()[:2])
    sharding = DefaultSharding()
    recorded: dict[str, list[object]] = {"gmm_prec": [], "tgmm_prec": [], "gmm_pet": []}

    def _mxu_operand(arr: jax.Array, prec_cfg: object) -> jax.Array:
      if prec_cfg in ("float32", "highest"):
        return arr.astype(jnp.float32)
      return arr.astype(jnp.bfloat16).astype(jnp.float32)

    def _make_fakes(*, honor_default_prec: bool):
      def _fgmm(
          *,
          lhs,
          rhs,
          group_sizes,
          rhs_scale,
          preferred_element_type,
          maybe_quantize_lhs,
          tile_info=None,
          transpose_rhs=False,
      ):
        del rhs_scale, tile_info, maybe_quantize_lhs
        cur_prec = jax.config.jax_default_matmul_precision if honor_default_prec else None
        recorded["gmm_prec"].append(cur_prec)
        recorded["gmm_pet"].append(jnp.dtype(preferred_element_type))
        rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
        return jax.lax.ragged_dot(
            _mxu_operand(lhs, cur_prec),
            _mxu_operand(rhs_eff, cur_prec),
            group_sizes,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        ).astype(preferred_element_type)

      def _ftgmm(
          *, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type, tile_info=None
      ):
        del rhs_scale, precision, tile_info
        cur_prec = jax.config.jax_default_matmul_precision if honor_default_prec else None
        recorded["tgmm_prec"].append(cur_prec)
        l_in = _mxu_operand(lhs, cur_prec)
        r_in = _mxu_operand(rhs, cur_prec)
        gs = group_sizes[:num_actual_groups].astype(jnp.int32)
        ends = jnp.cumsum(gs)
        starts = ends - gs
        rows = jnp.arange(l_in.shape[0], dtype=jnp.int32)[None, :]
        mask = (rows >= starts[:, None]) & (rows < ends[:, None])
        return jnp.einsum(
            "gmk,mn->gkn",
            jnp.where(mask[:, :, None], l_in[None, :, :], 0.0),
            r_in,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        ).astype(preferred_element_type)

      return _fgmm, _ftgmm

    # 1. Float32 path activates jax_default_matmul_precision="float32" inside gmm_v2 & tgmm_v2.
    x_f32, w_f32, idx_f32, _ = _make_routing_inputs(
        batch=2, length=8, embed=128, num_experts=4, top_k=2, dtype=jnp.float32
    )
    wi0_f32, wi1_f32, wo_f32 = _make_expert_weights(num_experts=4, embed=128, mlp=256, dtype=jnp.float32)
    gu_f32 = jnp.stack([wi0_f32, wi1_f32], axis=2)
    cot_f32 = jax.random.normal(jax.random.key(91), x_f32.shape, dtype=jnp.float32)

    @jax.jit
    def ref_f32_fn(xi, gui, dni):
      def _loss(x_in, gu_in, dn_in):
        y = m3_moe.DENSE.fused(x_in, w_f32, idx_f32, gu_in, dn_in)
        return jnp.mean(jnp.sum(y.astype(jnp.float32) * cot_f32, axis=-1)), y

      (_, y_out), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(xi, gui, dni)
      return y_out, grads

    ref_f32_out, ref_f32_grads = ref_f32_fn(x_f32, gu_f32, wo_f32)
    ex_tp = m3_moe.MoEExecutor(kind="gmm_v2", batch="data", experts="expert", mlp="tensor")

    fgmm_ok, ftgmm_ok = _make_fakes(honor_default_prec=True)
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fgmm_ok),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=ftgmm_ok),
        jax.set_mesh(mesh),
    ):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      gu_s = NamedSharding(mesh, sharding("gate_up_proj", ("experts", "expert_embed", None, "expert_mlp")))
      dn_s = NamedSharding(mesh, sharding("down_proj", ("experts", "expert_mlp", "expert_embed")))
      x_d = jax.device_put(x_f32, tok_s)
      gu_d = jax.device_put(gu_f32, gu_s)
      dn_d = jax.device_put(wo_f32, dn_s)
      cot_d = jax.device_put(cot_f32, tok_s)

      @jax.jit
      def run_f32(xi, gui, dni):
        def _loss(x_in, gu_in, dn_in):
          y = ex_tp.fused(x_in, w_f32, idx_f32, gu_in, dn_in)
          return jnp.mean(jnp.sum(y.astype(jnp.float32) * cot_d, axis=-1)), y

        (_, y_out), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(xi, gui, dni)
        return y_out, grads

      got_f32_out, got_f32_grads = run_f32(x_d, gu_d, dn_d)

    self.assertTrue(all(p == "float32" for p in recorded["gmm_prec"]))
    self.assertTrue(all(p == "float32" for p in recorded["tgmm_prec"]))
    np.testing.assert_allclose(np.asarray(got_f32_out), np.asarray(ref_f32_out), rtol=1e-3, atol=1e-3)
    for g_got, g_ref in zip(got_f32_grads, ref_f32_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-3, atol=1e-3)

    # Negative control: bf16-MXU rounding on float32 violates 1e-3 tolerance.
    fgmm_bad, ftgmm_bad = _make_fakes(honor_default_prec=False)
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fgmm_bad),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=ftgmm_bad),
        jax.set_mesh(mesh),
    ):
      bad_f32_out = jax.jit(lambda xi, gui, dni: ex_tp.fused(xi, w_f32, idx_f32, gui, dni))(x_d, gu_d, dn_d)
    self.assertGreater(
        float(np.max(np.abs(np.asarray(bad_f32_out, dtype=np.float32) - np.asarray(ref_f32_out, dtype=np.float32)))), 1e-3
    )

    # 2. EP=1, TP=2 bfloat16 keeps gate_up in bf16 (DEFAULT) and down_proj output in float32 across TP psum.
    recorded["gmm_prec"].clear()
    recorded["gmm_pet"].clear()
    x_bf, w_bf, idx_bf, _ = _make_routing_inputs(batch=2, length=8, embed=128, num_experts=4, top_k=2, dtype=jnp.bfloat16)
    wi0_bf, wi1_bf, wo_bf = _make_expert_weights(num_experts=4, embed=128, mlp=256, dtype=jnp.bfloat16)
    gu_bf = jnp.stack([wi0_bf, wi1_bf], axis=2)
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fgmm_ok),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=ftgmm_ok),
        jax.set_mesh(mesh),
    ):
      out_bf = jax.jit(lambda xi, gui, dni: ex_tp.fused(xi, w_bf, idx_bf, gui, dni))(
          jax.device_put(x_bf, tok_s), jax.device_put(gu_bf, gu_s), jax.device_put(wo_bf, dn_s)
      )
    self.assertEqual(out_bf.dtype, jnp.bfloat16)
    self.assertTrue(all(p is None for p in recorded["gmm_prec"]))
    self.assertEqual(recorded["gmm_pet"], [jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)])

  def test_cpu_ragged_all_to_all_ref_honors_non_contiguous_and_reordered_output_offsets(self):
    n = jax.device_count()
    if n < 2:
      self.skipTest(f"Requires >= 2 devices; got {n}.")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("ep",))

    # Rank 0 sends [10] to rank 0 @ offset 2 and [20, 30] to rank 1 @ offset 1.
    # Rank 1 sends [40] to rank 0 @ offset 0 and [50] to rank 1 @ offset 3.
    operand = jnp.array(
        [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [99.0, 9.0], [40.0, 4.0], [50.0, 5.0], [88.0, 8.0], [77.0, 7.0]],
        dtype=jnp.float32,
    )
    output_init = jnp.full((8, 2), -7.0, dtype=jnp.float32)
    in_off = jnp.array([[0, 1], [0, 1]], dtype=jnp.int32)
    send_sz = jnp.array([[1, 2], [1, 1]], dtype=jnp.int32)
    out_off = jnp.array([[2, 1], [0, 3]], dtype=jnp.int32)
    recv_sz = jnp.array([[1, 1], [2, 1]], dtype=jnp.int32)
    cot = jax.random.normal(jax.random.key(91), (8, 2), dtype=jnp.float32)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("ep", None), P("ep", None), P("ep", None), P("ep", None), P("ep", None), P("ep", None)),
        out_specs=P("ep", None),
    )
    def run_ref(op, out, io, ss, oo, rs):
      return _cpu_ragged_all_to_all_ref(op[0] if op.ndim == 3 else op, out, io[0], ss[0], oo[0], rs[0], axis_name="ep")

    got = run_ref(operand, output_init, in_off, send_sz, out_off, recv_sz)
    expected = jnp.array(
        [
            [40.0, 4.0],
            [-7.0, -7.0],
            [10.0, 1.0],
            [-7.0, -7.0],
            [-7.0, -7.0],
            [20.0, 2.0],
            [30.0, 3.0],
            [50.0, 5.0],
        ],
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), rtol=0.0, atol=0.0)

    d_op, d_out = jax.grad(
        lambda op, out: jnp.sum(run_ref(op, out, in_off, send_sz, out_off, recv_sz) * cot),
        argnums=(0, 1),
    )(operand, output_init)
    expected_d_op = jnp.array(
        [cot[2], cot[5], cot[6], jnp.zeros(2), cot[0], cot[7], jnp.zeros(2), jnp.zeros(2)],
        dtype=jnp.float32,
    )
    expected_d_out = jnp.array(
        [jnp.zeros(2), cot[1], jnp.zeros(2), cot[3], cot[4], jnp.zeros(2), jnp.zeros(2), jnp.zeros(2)],
        dtype=jnp.float32,
    )
    np.testing.assert_allclose(np.asarray(d_op), np.asarray(expected_d_op), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(d_out), np.asarray(expected_d_out), rtol=0.0, atol=0.0)

  def test_sparsecore_ragged_sort_guard(self):
    """Validates SparseCore ragged-sort eligibility guards across TPU generations and dtypes."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    def _check_guard(num_rows, hidden_size, dtype, *, sc_info, num_lanes=128):
      fake_info = SimpleNamespace(num_lanes=num_lanes, sparse_core=sc_info)
      with (
          mock.patch.object(pltpu, "is_tpu_device", return_value=True),
          mock.patch.object(pltpu, "get_tpu_info", return_value=fake_info),
      ):
        return m3_moe._can_use_sparsecore_ragged_sort(num_rows, hidden_size, dtype)  # pylint: disable=protected-access

    # v5e (`sparse_core=None`) always falls back cleanly.
    self.assertFalse(_check_guard(32, 1024, jnp.bfloat16, sc_info=None))
    self.assertFalse(_check_guard(32, 2560, jnp.float32, sc_info=None))

    # tpu7x (`2 * 16 = 32` subcores, `num_simd_lanes = 16`): requires `D >= 1024` and `D % 256 == 0`.
    sc_7x = SimpleNamespace(num_cores=2, num_subcores=16, num_lanes=16)
    for bad_d in (128, 256, 512, 768, 1152, 1408, 1920):
      self.assertFalse(_check_guard(32, bad_d, jnp.bfloat16, sc_info=sc_7x), msg=f"Expected False for D={bad_d}")
    for ok_d in (1024, 1280, 1536, 2048, 2560, 4096):
      self.assertTrue(_check_guard(32, ok_d, jnp.bfloat16, sc_info=sc_7x), msg=f"Expected True for D={ok_d}")
      self.assertTrue(_check_guard(32, ok_d, jnp.float32, sc_info=sc_7x), msg=f"Expected True for f32 D={ok_d}")
    # Odd `bfloat16` row count violates 32-bit HBM packing in `ragged_gather`, while even `bf16` and odd `f32` pass.
    self.assertFalse(_check_guard(3, 1024, jnp.bfloat16, sc_info=sc_7x))
    self.assertTrue(_check_guard(4, 1024, jnp.bfloat16, sc_info=sc_7x))
    self.assertTrue(_check_guard(3, 1024, jnp.float32, sc_info=sc_7x))
    self.assertFalse(_check_guard(32, 1024, jnp.float16, sc_info=sc_7x))

    # v6e (`2 * 16 = 32` subcores, `num_simd_lanes = 8`): requires `D >= 2048` and `D % 512 == 0`.
    sc_v6e = SimpleNamespace(num_cores=2, num_subcores=16, num_lanes=8)
    self.assertFalse(_check_guard(32, 1024, jnp.bfloat16, sc_info=sc_v6e))
    self.assertFalse(_check_guard(32, 1536, jnp.bfloat16, sc_info=sc_v6e))
    self.assertTrue(_check_guard(32, 2048, jnp.bfloat16, sc_info=sc_v6e))
    self.assertTrue(_check_guard(32, 2560, jnp.bfloat16, sc_info=sc_v6e))

    # v5p (`4 * 16 = 64` subcores, `num_simd_lanes = 8`): requires `D >= 4096` and `D % 1024 == 0`.
    sc_v5p = SimpleNamespace(num_cores=4, num_subcores=16, num_lanes=8)
    self.assertFalse(_check_guard(32, 2048, jnp.bfloat16, sc_info=sc_v5p))
    self.assertFalse(_check_guard(32, 3072, jnp.bfloat16, sc_info=sc_v5p))
    self.assertTrue(_check_guard(32, 4096, jnp.bfloat16, sc_info=sc_v5p))

  @parameterized.named_parameters(
      ("ep1_f32", {"fsdp": 2, "expert": 1, "tensor": 2}, jnp.float32, 1e-4),
      ("ep1_bf16", {"fsdp": 2, "expert": 1, "tensor": 2}, jnp.bfloat16, 2e-2),
      ("ep2_f32", {"fsdp": 1, "expert": 2, "tensor": 2}, jnp.float32, 1e-4),
      ("ep2_bf16", {"fsdp": 1, "expert": 2, "tensor": 2}, jnp.bfloat16, 2e-2),
  )
  def test_sparsecore_ragged_sort_fallback_parity(self, ici, dt, tol):
    """Fallback execution preserves dtype and gradients for both EP=1 and EP=2 when SparseCore is unavailable."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    mesh = create_mesh(ici=ici, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(batch=4, length=4, embed=16, num_experts=4, top_k=2, dtype=dt, seed=81)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, dtype=dt, seed=82)
    cot = jax.random.normal(jax.random.key(83), x.shape, dtype=dt)

    def _loss_with(fn, a, w0, w1, w2):
      out = fn(a, weights, indices, w0, w1, w2)
      return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    (_, ref_out), ref_grads = jax.jit(
        jax.value_and_grad(functools.partial(_loss_with, m3_moe.DENSE), argnums=(0, 1, 2, 3), has_aux=True)
    )(x, wi_0, wi_1, wo)

    def fake_gmm_f(
        *,
        lhs,
        rhs,
        group_sizes,
        rhs_scale,
        preferred_element_type,
        maybe_quantize_lhs,
        tile_info=None,
        transpose_rhs=False,
    ):
      del rhs_scale, tile_info, maybe_quantize_lhs
      rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
          preferred_element_type
      )

    def fake_tgmm_f(
        *,
        lhs,
        rhs,
        group_sizes,
        num_actual_groups=None,
        rhs_scale=None,
        precision=None,
        preferred_element_type,
        tile_info=None,
    ):
      del rhs_scale, precision, tile_info
      num_groups = group_sizes.shape[0] if num_actual_groups is None else num_actual_groups
      _, vjp_fn = jax.vjp(
          lambda r_w: jax.lax.ragged_dot(lhs, r_w, group_sizes, preferred_element_type=jnp.float32),
          jnp.zeros((num_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
      )
      (drhs,) = vjp_fn(rhs.astype(jnp.float32))
      return drhs.astype(preferred_element_type)

    def fake_ra2a_f(operand, output, in_off, send_sz, out_off, recv_sz, *, axis_name):
      return _cpu_ragged_all_to_all_ref(operand, output, in_off, send_sz, out_off, recv_sz, axis_name=axis_name)

    exec_fb = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        use_ragged_sort=True,
    )
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(pltpu, "is_tpu_device", return_value=True),
        mock.patch.object(
            pltpu, "get_tpu_info", return_value=SimpleNamespace(num_lanes=128, sparse_core=None, generation=6)
        ),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fake_gmm_f),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=fake_tgmm_f),
        mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=fake_ra2a_f),
        mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=AssertionError("sort must not run")),
        mock.patch.object(ragged_sort, "a2a_ragged_unsort", side_effect=AssertionError("unsort must not run")),
        jax.set_mesh(mesh),
    ):
      (_, got_out), got_grads = jax.jit(
          jax.value_and_grad(functools.partial(_loss_with, exec_fb), argnums=(0, 1, 2, 3), has_aux=True)
      )(x, wi_0, wi_1, wo)
      self.assertEqual(got_out.dtype, dt)
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=tol, atol=tol)
      for g_got, g_ref in zip(got_grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=tol, atol=tol)

  @staticmethod
  def _fake_gmm_f(
      *,
      lhs,
      rhs,
      group_sizes,
      rhs_scale,
      preferred_element_type,
      maybe_quantize_lhs,
      tile_info=None,
      transpose_rhs=False,
  ):
    """CPU `ragged_dot` stand-in matching `gmm_v2` signature."""
    del rhs_scale, tile_info, maybe_quantize_lhs
    rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
    return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
        preferred_element_type
    )

  @staticmethod
  def _fake_tgmm_f(
      *,
      lhs,
      rhs,
      group_sizes,
      num_actual_groups=None,
      rhs_scale=None,
      precision=None,
      preferred_element_type,
      tile_info=None,
  ):
    """CPU `ragged_dot` VJP stand-in matching `tgmm_v2` signature."""
    del rhs_scale, precision, tile_info
    num_groups = group_sizes.shape[0] if num_actual_groups is None else num_actual_groups
    _, vjp_fn = jax.vjp(
        lambda r_w: jax.lax.ragged_dot(lhs, r_w, group_sizes, preferred_element_type=jnp.float32),
        jnp.zeros((num_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
    )
    (drhs,) = vjp_fn(rhs.astype(jnp.float32))
    return drhs.astype(preferred_element_type)

  def _check_ep_ragged_exchange_nan_empty(self, mesh, *, embed: int, dtype):
    """Verifies direct `_ep_ragged_exchange` fwd+bwd under `check_vma=True` and `_nan_empty`."""
    counts_d = jax.device_put(
        jnp.array([[1, 2, 0, 1], [0, 2, 1, 0], [2, 0, 1, 1], [1, 1, 1, 0]], dtype=jnp.int32),
        NamedSharding(mesh, P()),
    )
    ex_in = jax.device_put(
        jax.random.normal(jax.random.key(104), (4 * 4, embed), dtype=dtype),
        NamedSharding(mesh, P("expert", None)),
    )
    ex_cot = jax.device_put(
        jax.random.normal(jax.random.key(105), (4 * 6, embed), dtype=dtype),
        NamedSharding(mesh, P("expert", None)),
    )
    self.assertEqual(
        m3_moe._can_tile_ra2a_3d(ex_in),  # pylint: disable=protected-access
        embed % 1024 == 0 and jnp.dtype(dtype).itemsize >= 2,
    )

    def _fake_ra2a_f(operand, output, in_off, send_sz, out_off, recv_sz, *, axis_name):
      return _cpu_ragged_all_to_all_ref(operand, output, in_off, send_sz, out_off, recv_sz, axis_name=axis_name)

    def _make_exchange_fn(is_tpu: bool):
      @jax.jit
      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(P("expert", None), P("expert", None), P()),
          out_specs=(P("expert", None), P("expert", None)),
          check_vma=True,
      )
      def _run(x_loc, cot_loc, c_mat):
        ep_id = jax.lax.axis_index("expert")
        y, vjp_fn = jax.vjp(
            lambda a: m3_moe._ep_ragged_exchange(  # pylint: disable=protected-access
                a, 6, c_mat, ep_id, "expert", is_tpu=is_tpu, zero_unwritten_fwd=True, zero_unwritten_bwd=True
            ),
            x_loc,
        )
        (dx,) = vjp_fn(cot_loc)
        return y, dx

      return _run

    with jax.set_mesh(mesh):
      with (
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=_fake_ra2a_f),
          mock.patch.object(jax.lax, "empty", side_effect=_nan_empty) as empty_spy,
      ):
        ex_y, ex_dx = _make_exchange_fn(True)(ex_in, ex_cot, counts_d)
      self.assertGreater(empty_spy.call_count, 0)
      ref_y, ref_dx = _make_exchange_fn(False)(ex_in, ex_cot, counts_d)
    self.assertTrue(bool(jnp.all(jnp.isfinite(ex_y))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(ex_dx))))
    np.testing.assert_array_equal(np.asarray(ex_y), np.asarray(ref_y))
    np.testing.assert_array_equal(np.asarray(ex_dx), np.asarray(ref_dx))

  def _run_ep_dispatch_round_nan_empty_bundle(
      self,
      mesh,
      *,
      embed: int,
      dtype,
      executors: tuple[m3_moe.MoEExecutor, ...],
      check_cpu_ref: bool = False,
  ):
    """Runs bundled dropless, capped-overflow, and bounded-overflow `_ep_dispatch_round` checks under `_nan_empty`."""
    sharding = DefaultSharding()
    num_experts, top_k, mlp = 8, 2, 8
    x = jax.random.normal(jax.random.key(101), (4, 3, embed), dtype=dtype)
    weights = jax.nn.softmax(jax.random.normal(jax.random.key(102), (4, 3, top_k), dtype=jnp.float32), axis=-1).astype(
        dtype
    )
    # Include `-1` masked slots and heavy rank-0 skew so overflow drops/rounds and 0-recv ranks occur.
    indices = jnp.array(
        [
            [[-1, -1], [0, 1], [0, 2]],
            [[0, 1], [0, 3], [0, 4]],
            [[0, 2], [0, 5], [0, 6]],
            [[0, 1], [1, 7], [-1, 2]],
        ],
        dtype=jnp.int32,
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=embed, mlp=mlp, dtype=dtype, seed=103)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    cotangent = jax.random.normal(jax.random.key(106), x.shape, dtype=jnp.float32)

    sort_calls = {"count": 0}

    def _fake_sort_f(operand, indices_perm, num_valid=None):
      sort_calls["count"] += 1
      out = m3_moe._permute_rows(operand, indices_perm)  # pylint: disable=protected-access
      if num_valid is not None:
        out = jnp.where((jnp.arange(operand.shape[0], dtype=jnp.int32) < num_valid)[:, None], out, 0)
      return out

    def _fake_ra2a_f(operand, output, in_off, send_sz, out_off, recv_sz, *, axis_name):
      return _cpu_ragged_all_to_all_ref(operand, output, in_off, send_sz, out_off, recv_sz, axis_name=axis_name)

    expect_ragged_sort = any(ex.use_ragged_sort for ex in executors)

    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      gu_s = NamedSharding(mesh, sharding("gate_up_proj", ("experts", "expert_embed", None, "expert_mlp")))
      dn_s = NamedSharding(mesh, sharding("down_proj", ("experts", "expert_mlp", "expert_embed")))
      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(indices, rk_s)
      cot_d = jax.device_put(cotangent, tok_s)
      gu_d = jax.device_put(w_gu, gu_s)
      dn_d = jax.device_put(wo, dn_s)

      def _run_bundle():
        def _loss_all(xi, wi, gui, dni):
          outs = [m3_moe.routed_experts_fused(xi, wi, idx_d, gui, dni, executor=ex) for ex in executors]
          loss = sum(jnp.mean(jnp.sum(o.astype(jnp.float32) * cot_d, axis=-1)) for o in outs)
          return loss, outs

        return jax.jit(jax.value_and_grad(_loss_all, argnums=(0, 1, 2, 3), has_aux=True))(x_d, w_d, gu_d, dn_d)

      with (
          mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
          mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=expect_ragged_sort),
          mock.patch.object(gmm_v2, "gmm_v2", side_effect=self._fake_gmm_f),
          mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=self._fake_tgmm_f),
          mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=_fake_sort_f),
          mock.patch.object(ragged_sort, "a2a_ragged_unsort", side_effect=_fake_sort_f),
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=_fake_ra2a_f),
      ):
        (_, ref_tpu_outs), ref_tpu_grads = _run_bundle()

      sort_calls["count"] = 0
      with (
          mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
          mock.patch.object(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=expect_ragged_sort),
          mock.patch.object(gmm_v2, "gmm_v2", side_effect=self._fake_gmm_f),
          mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=self._fake_tgmm_f),
          mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=_fake_sort_f),
          mock.patch.object(ragged_sort, "a2a_ragged_unsort", side_effect=_fake_sort_f),
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=_fake_ra2a_f),
          mock.patch.object(jax.lax, "empty", side_effect=_nan_empty) as empty_spy,
      ):
        (_, got_outs), got_grads = _run_bundle()
      self.assertGreater(empty_spy.call_count, 0)
      if expect_ragged_sort:
        self.assertGreater(sort_calls["count"], 0)

      for idx_mode, (got_y, ref_y) in enumerate(zip(got_outs, ref_tpu_outs)):
        self.assertTrue(bool(jnp.all(jnp.isfinite(got_y))), msg=f"NaN output at mode {idx_mode}")
        np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))
      for i, (g_got, g_tpu) in enumerate(zip(got_grads, ref_tpu_grads)):
        self.assertTrue(bool(jnp.all(jnp.isfinite(g_got))), msg=f"NaN grad[{i}]")
        np.testing.assert_array_equal(np.asarray(g_got), np.asarray(g_tpu))

      tol = 2e-2 if dtype == jnp.bfloat16 else 1e-4
      dense_y = jax.jit(lambda xi, wi, gui, dni: m3_moe.DENSE.fused(xi, wi, idx_d, gui, dni))(x, weights, w_gu, wo)
      np.testing.assert_allclose(np.asarray(got_outs[0]), np.asarray(dense_y), rtol=tol, atol=tol)
      np.testing.assert_allclose(np.asarray(got_outs[2]), np.asarray(dense_y), rtol=tol, atol=tol)
      # Negative control: capped overflow mode (`rbf=0.5`) actually drops tokens relative to dense.
      self.assertGreater(
          float(np.max(np.abs(np.asarray(got_outs[1], dtype=np.float32) - np.asarray(dense_y, dtype=np.float32)))),
          1e-2,
      )

      if check_cpu_ref:
        with (
            mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=False),
            mock.patch.object(gmm_v2, "gmm_v2", side_effect=self._fake_gmm_f),
            mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=self._fake_tgmm_f),
        ):
          (_, ref_cpu_outs), ref_cpu_grads = _run_bundle()
        for got_y, cpu_y in zip(got_outs, ref_cpu_outs):
          np.testing.assert_array_equal(np.asarray(got_y), np.asarray(cpu_y))
        for g_got, g_cpu in zip(got_grads, ref_cpu_grads):
          np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_cpu), rtol=5e-2, atol=1e-3)

  def test_ep_dispatch_round_nan_empty_dropless_overflow_and_masked_tokens(self):
    """Fast PR NaN-safety check for `_ep_ragged_exchange` (`check_vma=True`, rank-3) and `_ep_dispatch_round`."""
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
    self._check_ep_ragged_exchange_nan_empty(mesh, embed=1024, dtype=jnp.bfloat16)
    self._check_ep_ragged_exchange_nan_empty(mesh, embed=16, dtype=jnp.float32)
    executors = (
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=False,
            ragged_buffer_factor=-1.0,
            dropless_buffer_factor=0.0,
        ),
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=True,
            ragged_buffer_factor=0.5,
            dropless_buffer_factor=0.0,
        ),
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=True,
            ragged_buffer_factor=-1.0,
            dropless_buffer_factor=1.5,
        ),
    )
    self._run_ep_dispatch_round_nan_empty_bundle(mesh, embed=16, dtype=jnp.float32, executors=executors)

  @parameterized.named_parameters(
      ("xla_sort_d1024_bf16", False, 1024, jnp.bfloat16),
      ("ragged_sort_d1024_bf16", True, 1024, jnp.bfloat16),
  )
  @pytest.mark.scheduled_only
  def test_ep_dispatch_round_nan_empty_d1024_scheduled(self, use_ragged_sort, embed, dtype):
    """Scheduled: `d=1024` bf16 `_ep_dispatch_round` NaN-safety + CPU parity across dropless and overflow."""
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
    executors = (
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=use_ragged_sort,
            ragged_buffer_factor=-1.0,
            dropless_buffer_factor=0.0,
        ),
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=use_ragged_sort,
            ragged_buffer_factor=0.5,
            dropless_buffer_factor=0.0,
        ),
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=use_ragged_sort,
            ragged_buffer_factor=-1.0,
            dropless_buffer_factor=0.5,
        ),
    )
    self._run_ep_dispatch_round_nan_empty_bundle(mesh, embed=embed, dtype=dtype, executors=executors, check_cpu_ref=True)


@pytest.mark.tpu_only
class TPUExecutionParityTest(parameterized.TestCase):
  """Executes real TPU `gmm_v2`/`tgmm_v2`, `ragged_all_to_all`, and SparseCore `ragged_sort` on TPU hardware."""

  def setUp(self):
    super().setUp()
    if not any(d.platform == "tpu" for d in jax.devices()):
      self.skipTest("Requires TPU hardware.")
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 TPU devices; got {jax.device_count()}.")

  @parameterized.named_parameters(
      ("gmm_v2_f32", jnp.float32, 128, 256, False, 1e-3),
      ("gmm_v2_bf16_ragged_sort", jnp.bfloat16, 2048, 256, True, 2e-2),
  )
  def test_tpu_ep_tp_forward_and_grad_parity(self, dtype, embed, mlp, use_ragged_sort, tol):
    devices = jax.devices()
    n = len(devices)
    mesh = create_mesh(ici={"data": 1, "fsdp": n // 4, "expert": 2, "tensor": 2}, devices=devices)
    sharding = DefaultSharding()

    batch = n
    x, weights, indices, _ = _make_routing_inputs(
        batch=batch, length=16, embed=embed, num_experts=4, top_k=2, dtype=dtype
    )
    indices = indices.at[0, 0, 1].set(-1)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=embed, mlp=mlp, dtype=dtype)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cotangent = jax.random.normal(jax.random.key(61), x.shape, dtype=jnp.float32)

    ref_mesh = create_mesh(devices=devices[:1])
    with jax.set_mesh(ref_mesh):

      @jax.jit
      def ref_step_fn(xi, gui, dni):
        def ref_loss_fn(x_in, gu_in, dn_in):
          y = m3_moe.DENSE.fused(x_in, weights, indices, gu_in, dn_in)
          return jnp.mean(jnp.sum(y.astype(jnp.float32) * cotangent, axis=-1)), y

        (_, y), grads = jax.value_and_grad(ref_loss_fn, argnums=(0, 1, 2), has_aux=True)(xi, gui, dni)
        return y, grads

      ref_out, ref_grads = ref_step_fn(x, w_gu_4d, wo)

    exec_tpu = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch=("data", "fsdp", "expert"),
        experts="expert",
        mlp="tensor",
        use_ragged_sort=use_ragged_sort,
    )

    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      gu_s = NamedSharding(mesh, sharding("gate_up_proj", ("experts", "expert_embed", None, "expert_mlp")))
      dn_s = NamedSharding(mesh, sharding("down_proj", ("experts", "expert_mlp", "expert_embed")))

      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(indices, rk_s)
      cot_d = jax.device_put(cotangent, tok_s)
      gu_d = jax.device_put(w_gu_4d, gu_s)
      dn_d = jax.device_put(wo, dn_s)

      @jax.jit
      def step_fn(xi, gui, dni):
        def loss_fn(x_in, gu_in, dn_in):
          y = exec_tpu.fused(x_in, w_d, idx_d, gu_in, dn_in)
          return jnp.mean(jnp.sum(y.astype(jnp.float32) * cot_d, axis=-1)), y

        (loss, y), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(xi, gui, dni)
        return loss, y, grads

      with (
          mock.patch.object(ragged_sort, "a2a_ragged_sort", wraps=ragged_sort.a2a_ragged_sort) as sort_spy,
          mock.patch.object(ragged_sort, "a2a_ragged_unsort", wraps=ragged_sort.a2a_ragged_unsort) as unsort_spy,
      ):
        compiled = step_fn.lower(x_d, gu_d, dn_d).compile()
      self.assertIn("ragged-all-to-all", compiled.as_text())
      if use_ragged_sort:
        self.assertGreaterEqual(sort_spy.call_count, 1)
        self.assertGreaterEqual(unsort_spy.call_count, 1)
      else:
        self.assertEqual(sort_spy.call_count, 0)
        self.assertEqual(unsort_spy.call_count, 0)
      loss, got_out, got_grads = compiled(x_d, gu_d, dn_d)
      _, pert_out, pert_grads = step_fn(x_d, gu_d + jnp.asarray(0.25, dtype=dtype), dn_d)

    self.assertTrue(bool(jnp.isfinite(loss)))
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=tol, atol=tol)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=tol, atol=tol)
    self.assertGreater(
        float(np.max(np.abs(np.asarray(pert_out, dtype=np.float32) - np.asarray(ref_out, dtype=np.float32)))),
        1e-2,
    )
    for g_pert, g_ref in zip(pert_grads, ref_grads):
      self.assertGreater(
          float(np.max(np.abs(np.asarray(g_pert, dtype=np.float32) - np.asarray(g_ref, dtype=np.float32)))),
          tol,
      )

  @parameterized.named_parameters(
      ("bf16_default", jnp.bfloat16, jax.lax.Precision.DEFAULT, 1e-3),
      ("f32_highest", jnp.float32, jax.lax.Precision.HIGHEST, 1e-5),
  )
  def test_tpu_tokamax_gmm_v2_matches_forked_kernel_parity(self, dtype, precision, tol):
    # pylint: disable=g-import-not-at-top,import-outside-toplevel
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as fork_gmm_v2
    from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as fork_tgmm_v2
    # pylint: enable=g-import-not-at-top,import-outside-toplevel
    if gmm_v2 is fork_gmm_v2 or tgmm_v2 is fork_tgmm_v2:
      self.skipTest("Upstream tokamax._src.ops.gmm_v2 is not available.")

    k1, k2, k3 = jax.random.split(jax.random.key(81), 3)
    lhs = jax.random.normal(k1, (300, 160), dtype=dtype)
    rhs = jax.random.normal(k2, (4, 160, 192), dtype=dtype)
    group_sizes = jnp.array([75, 0, 120, 65], dtype=jnp.int32)
    cotangent = jax.random.normal(k3, (300, 192), dtype=dtype)

    @jax.jit
    def run_upstream(l, r):
      def loss_fn(li, ri):
        y = m3_moe.grouped_matmul(li, ri, group_sizes, backend="gmm_v2", is_tpu=True, precision=precision)
        return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32)), y

      (_, y), grads = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(l, r)
      return y, grads

    @jax.jit
    def run_fork(l, r):
      def loss_fn(li, ri):
        y = m3_moe.grouped_matmul(li, ri, group_sizes, backend="gmm_v2", is_tpu=True, precision=precision)
        return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32)), y

      (_, y), grads = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(l, r)
      return y, grads

    # Pin `run_upstream` to `_pallas_grouped_matmul` so both branches compare the same custom-VJP
    # path (upstream `tokamax._src.ops.gmm_v2` vs the deprecated fork) at tight bf16/f32 tolerance;
    # public `tokamax.ragged_dot(implementation='mosaic_tpu_v2')` is covered in `tokamax_tpu_parity_test.py`.
    with (
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=False),
        mock.patch.object(gmm_v2, "gmm_v2", wraps=gmm_v2.gmm_v2) as up_gmm_spy,
        mock.patch.object(tgmm_v2, "tgmm_v2", wraps=tgmm_v2.tgmm_v2) as up_tgmm_spy,
    ):
      up_out, up_grads = run_upstream(lhs, rhs)
    self.assertEqual(up_gmm_spy.call_count, 2)
    self.assertEqual(up_tgmm_spy.call_count, 1)

    with (
        mock.patch.dict(
            sys.modules,
            {
                "tokamax._src.ops.gmm_v2": None,
                "tokamax._src.ops.gmm_v2.gmm_v2": None,
                "tokamax._src.ops.gmm_v2.tgmm_v2": None,
            },
        ),
        mock.patch.object(fork_gmm_v2, "gmm_v2", wraps=fork_gmm_v2.gmm_v2) as fk_gmm_spy,
        mock.patch.object(fork_tgmm_v2, "tgmm_v2", wraps=fork_tgmm_v2.tgmm_v2) as fk_tgmm_spy,
    ):
      fk_out, fk_grads = run_fork(lhs, rhs)
    self.assertEqual(fk_gmm_spy.call_count, 2)
    self.assertEqual(fk_tgmm_spy.call_count, 1)

    np.testing.assert_allclose(
        np.asarray(up_out, dtype=np.float32), np.asarray(fk_out, dtype=np.float32), rtol=tol, atol=tol
    )
    for g_up, g_fk in zip(up_grads, fk_grads):
      np.testing.assert_allclose(
          np.asarray(g_up, dtype=np.float32), np.asarray(g_fk, dtype=np.float32), rtol=tol, atol=tol
      )

  def test_tpu_ungated_tokamax_bf16_norm_overflow_grad_parity(self):
    devices = jax.devices()
    n = len(devices)
    mesh = create_mesh(ici={"data": 1, "fsdp": n // 4, "expert": 2, "tensor": 2}, devices=devices)
    sharding = DefaultSharding()
    num_experts, embed, mlp, batch, length, top_k = 4, 256, 256, n, 16, 2
    x, weights, indices, _ = _make_routing_inputs(
        batch=batch, length=length, embed=embed, num_experts=num_experts, top_k=top_k, dtype=jnp.bfloat16, seed=71
    )
    indices = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), indices.shape)
    stats = m3_moe.compute_ep_overflow_stats(
        indices, num_experts=num_experts, ep_size=2, dropless_buffer_factor=1.25, num_ep_groups=n // 4
    )
    self.assertTrue(stats["overflow_triggered"])
    self.assertEqual(stats["tokens_dropped"], 0)
    up, down, norm_w = _make_ungated_weights(num_experts=num_experts, embed=embed, mlp=mlp, seed=72)
    up, down = up.astype(jnp.bfloat16), down.astype(jnp.bfloat16)
    cotangent = jax.random.normal(jax.random.key(73), x.shape, dtype=jnp.float32)

    def _run(ex, m, x_in, w_in, idx_in, u_in, d_in, nw_in, cot_in):
      with jax.set_mesh(m):

        @jax.jit
        def step(xi, wi, ui, di, nwi):
          def loss_fn(xa, wa, ua, da, nwa):
            y = ex.ungated(xa, wa, idx_in, ua, da, post_expert_norm_weight=nwa, post_expert_norm_eps=1e-6)
            return jnp.mean(jnp.sum(y.astype(jnp.float32) * cot_in, axis=-1)), y

          return jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(xi, wi, ui, di, nwi)

        return step(x_in, w_in, u_in, d_in, nw_in)

    (_, ref_out), ref_grads = _run(
        m3_moe.DENSE, create_mesh(devices=devices[:1]), x, weights, indices, up, down, norm_w, cotangent
    )
    exec_tpu = m3_moe.MoEExecutor(
        kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", dropless_buffer_factor=1.25
    )
    tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
    rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
    x_d, w_d = jax.device_put(x, tok_s), jax.device_put(weights, rk_s)
    idx_d, cot_d = jax.device_put(indices, rk_s), jax.device_put(cotangent, tok_s)
    up_d = jax.device_put(up, NamedSharding(mesh, P("expert", None, "tensor")))
    dn_d = jax.device_put(down, NamedSharding(mesh, P("expert", "tensor", None)))
    nw_d = jax.device_put(norm_w, NamedSharding(mesh, P("expert", None)))
    (loss, got_out), got_grads = _run(exec_tpu, mesh, x_d, w_d, idx_d, up_d, dn_d, nw_d, cot_d)
    (_, pert_out), _ = _run(exec_tpu, mesh, x_d, w_d, idx_d, up_d, dn_d, nw_d * 1.5, cot_d)

    self.assertTrue(bool(jnp.isfinite(loss)))
    np.testing.assert_allclose(
        np.asarray(got_out, dtype=np.float32), np.asarray(ref_out, dtype=np.float32), rtol=2e-2, atol=2e-2
    )
    for g_got, g_ref in zip(got_grads, ref_grads):
      self.assertEqual(g_got.dtype, g_ref.dtype)
      np.testing.assert_allclose(
          np.asarray(g_got, dtype=np.float32), np.asarray(g_ref, dtype=np.float32), rtol=2e-2, atol=2e-2
      )
    self.assertGreater(
        float(np.max(np.abs(np.asarray(pert_out, dtype=np.float32) - np.asarray(ref_out, dtype=np.float32)))), 1e-2
    )

  @parameterized.named_parameters(
      ("dispatch_mode_d1024_bf16_rank3", 1024, jnp.bfloat16, False, True, True),
      ("combine_mode_d1024_bf16_rank3", 1024, jnp.bfloat16, False, False, True),
      ("masked_mode_d1024_bf16_rank3", 1024, jnp.bfloat16, True, True, True),
      ("fallback_d640_bf16_rank2", 640, jnp.bfloat16, True, True, False),
  )
  def test_tpu_ep_ragged_exchange_hlo_zero_a2a_and_no_entry_buffer_broadcast(
      self, d_dim, dtype, zero_fwd, zero_bwd, expect_rank3
  ):
    """Verifies 0 `all-to-all` ops, 0 standalone ENTRY buffer-sized `broadcast` ops, and rank-3 HLO tiling."""
    devices = jax.devices()[:4]
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=devices)
    m_in, m_out = 32, 64
    counts = jnp.array(
        [[4, 6, 2, 4], [2, 8, 4, 2], [6, 2, 4, 4], [4, 4, 2, 8]],
        dtype=jnp.int32,
    )
    x = jax.random.normal(jax.random.key(201), (4 * m_in, d_dim), dtype=dtype)
    cot = jax.random.normal(jax.random.key(202), (4 * m_out, d_dim), dtype=dtype)

    with jax.set_mesh(mesh):
      x_d = jax.device_put(x, NamedSharding(mesh, P("expert", None)))
      cot_d = jax.device_put(cot, NamedSharding(mesh, P("expert", None)))
      c_d = jax.device_put(counts, NamedSharding(mesh, P()))

      @jax.jit
      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(P("expert", None), P("expert", None), P()),
          out_specs=(P("expert", None), P("expert", None)),
          check_vma=True,
      )
      def run_exchange(x_loc, cot_loc, c_mat):
        ep_id = jax.lax.axis_index("expert")
        y, vjp_fn = jax.vjp(
            lambda a: m3_moe._ep_ragged_exchange(  # pylint: disable=protected-access
                a,
                m_out,
                c_mat,
                ep_id,
                "expert",
                is_tpu=True,
                zero_unwritten_fwd=zero_fwd,
                zero_unwritten_bwd=zero_bwd,
            ),
            x_loc,
        )
        (dx,) = vjp_fn(cot_loc)
        return y, dx

      compiled = run_exchange.lower(x_d, cot_d, c_d).compile()
      hlo = compiled.as_text()

      a2a_lines = [ln.strip() for ln in hlo.splitlines() if "=" in ln and _ALL_TO_ALL_OP_RE.search(ln.split("=", 1)[1])]
      self.assertEmpty(a2a_lines, f"Expected 0 non-ragged all-to-all ops, got: {a2a_lines}")

      ra2a_lines = [
          ln.strip() for ln in hlo.splitlines() if "=" in ln and _RAGGED_ALL_TO_ALL_OP_RE.search(ln.split("=", 1)[1])
      ]
      self.assertGreaterEqual(len(ra2a_lines), 2, f"Expected fwd+bwd ragged-all-to-all ops, got: {ra2a_lines}")
      if expect_rank3:
        expected_lanes = f",{d_dim // 128},128]"
        self.assertTrue(
            all(expected_lanes in ln for ln in ra2a_lines),
            f"Expected rank-3 shape ending in {expected_lanes} in {ra2a_lines}",
        )
      else:
        not_expected = f",{d_dim // 128},128]"
        self.assertFalse(any(not_expected in ln for ln in ra2a_lines))

      # Inspect ENTRY block for any standalone buffer-sized `broadcast(`.
      entry_lines = []
      in_entry = False
      for ln in hlo.splitlines():
        if ln.startswith("ENTRY "):
          in_entry = True
        if in_entry:
          entry_lines.append(ln)
          if ln.strip() == "}":
            break
      self.assertNotEmpty(entry_lines, "Could not locate ENTRY computation in HLO.")

      min_buf_elems = min(m_in, m_out) * d_dim
      bad_bcasts = []
      for ln in entry_lines:
        if "=" not in ln:
          continue
        lhs, rhs = ln.split("=", 1)
        if re.search(r"\bbroadcast\(", rhs):
          m = re.search(r"\[([\d,]+)\]", lhs)
          if m:
            elems = math.prod(int(dim) for dim in m.group(1).split(","))
            if elems >= min_buf_elems:
              bad_bcasts.append(ln.strip())
      self.assertEmpty(bad_bcasts, f"Found standalone ENTRY buffer-sized broadcasts: {bad_bcasts}")

      if zero_fwd and zero_bwd:

        @jax.jit
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(P("expert", None), P("expert", None), P()),
            out_specs=(P("expert", None), P("expert", None)),
            check_vma=True,
        )
        def run_ref(x_loc, cot_loc, c_mat):
          ep_id = jax.lax.axis_index("expert")
          y, vjp_fn = jax.vjp(
              lambda a: m3_moe._ep_ragged_exchange(  # pylint: disable=protected-access
                  a, m_out, c_mat, ep_id, "expert", is_tpu=False
              ),
              x_loc,
          )
          (dx,) = vjp_fn(cot_loc)
          return y, dx

        got_y, got_dx = compiled(x_d, cot_d, c_d)
        ref_y, ref_dx = run_ref(x_d, cot_d, c_d)
        np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))
        np.testing.assert_array_equal(np.asarray(got_dx), np.asarray(ref_dx))

  @parameterized.named_parameters(
      ("xla_sort_d1024_bf16", False, 1024, jnp.bfloat16),
      ("ragged_sort_d2048_bf16", True, 2048, jnp.bfloat16),
  )
  def test_tpu_ep_dispatch_round_nan_empty_fwd_and_bwd(self, use_ragged_sort, embed, dtype):
    """Verifies real TPU `_ep_dispatch_round` fwd+bwd under `_nan_empty` (dropless, overflow, and masked tokens)."""
    devices = jax.devices()[:4]
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=devices)
    sharding = DefaultSharding()
    num_experts, top_k, mlp = 8, 2, 128

    x, weights, indices, _ = _make_routing_inputs(
        batch=4, length=8, embed=embed, num_experts=num_experts, top_k=top_k, dtype=dtype, seed=211
    )
    indices = indices.at[0, :4, :].set(-1)
    indices = indices.at[1, :, 0].set(0)
    indices = indices.at[2, :, 0].set(0)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=embed, mlp=mlp, dtype=dtype, seed=212)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    cotangent = jax.random.normal(jax.random.key(213), x.shape, dtype=jnp.float32)

    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      gu_s = NamedSharding(mesh, sharding("gate_up_proj", ("experts", "expert_embed", None, "expert_mlp")))
      dn_s = NamedSharding(mesh, sharding("down_proj", ("experts", "expert_mlp", "expert_embed")))
      x_d = jax.device_put(x, tok_s)
      w_d = jax.device_put(weights, rk_s)
      idx_d = jax.device_put(indices, rk_s)
      cot_d = jax.device_put(cotangent, tok_s)
      gu_d = jax.device_put(w_gu, gu_s)
      dn_d = jax.device_put(wo, dn_s)

      for rbf, dbf in ((-1.0, 0.0), (0.5, 0.0), (-1.0, 0.5)):
        ex = m3_moe.MoEExecutor(
            kind="gmm_v2",
            batch=("data", "fsdp", "expert"),
            experts="expert",
            use_ragged_sort=use_ragged_sort,
            ragged_buffer_factor=rbf,
            dropless_buffer_factor=dbf,
        )

        def _loss(xi, wi, gui, dni, executor=ex):
          y = m3_moe.routed_experts_fused(xi, wi, idx_d, gui, dni, executor=executor)
          return jnp.mean(jnp.sum(y.astype(jnp.float32) * cot_d, axis=-1)), y

        (_, ref_y), ref_grads = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(
            x_d, w_d, gu_d, dn_d
        )
        with mock.patch.object(jax.lax, "empty", side_effect=_nan_empty) as empty_spy:
          (_, got_y), got_grads = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(
              x_d, w_d, gu_d, dn_d
          )
        self.assertGreater(empty_spy.call_count, 0)

        self.assertTrue(bool(jnp.all(jnp.isfinite(got_y))), msg=f"NaN TPU output for rbf={rbf}, dbf={dbf}")
        np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))
        for i, (g_got, g_ref) in enumerate(zip(got_grads, ref_grads)):
          self.assertTrue(bool(jnp.all(jnp.isfinite(g_got))), msg=f"NaN TPU grad[{i}] for rbf={rbf}, dbf={dbf}")
          np.testing.assert_array_equal(np.asarray(g_got), np.asarray(g_ref))

  @parameterized.named_parameters(
      ("tokamax_uses_mosaic", "tokamax", "mosaic"),
      ("gmm_v2_uses_mosaic_tpu_v2", "gmm_v2", "mosaic_tpu_v2"),
  )
  def test_tpu_public_tokamax_dispatch_contract(self, kind: str, expected_impl: str):
    """Honors backend strictly: 'tokamax' -> 'mosaic', 'gmm_v2' -> 'mosaic_tpu_v2' on TPU gen >= 5."""
    import tokamax  # pylint: disable=import-outside-toplevel

    lhs = jax.random.normal(jax.random.key(61), (16, 32), dtype=jnp.bfloat16)
    rhs = jax.random.normal(jax.random.key(62), (4, 32, 24), dtype=jnp.bfloat16)
    group_sizes = jnp.array([4, 3, 5, 4], dtype=jnp.int32)
    ref_out, (ref_dlhs, ref_drhs) = jax.value_and_grad(
        lambda l, r: jnp.sum(m3_moe.grouped_matmul(l, r, group_sizes, backend="ragged_dot", is_tpu=False)),
        argnums=(0, 1),
    )(lhs, rhs)

    seen_impls: list[str] = []

    def fake_ragged_dot(*, lhs, rhs, group_sizes, preferred_element_type, precision, implementation):
      del precision
      seen_impls.append(implementation)
      self.assertEqual(lhs.shape[0] % 256, 0)
      self.assertEqual(lhs.shape[1] % 128, 0)
      self.assertEqual(rhs.shape[2] % 128, 0)
      gs = jnp.asarray(group_sizes, dtype=jnp.int32)
      return jax.lax.ragged_dot(lhs, rhs, gs, preferred_element_type=jnp.float32).astype(preferred_element_type)

    with (
        mock.patch.object(m3_kernels, "_tpu_generation_at_least", return_value=True),
        mock.patch.object(m3_kernels, "_tokamax_cross_compile_enabled", return_value=True),
        mock.patch.object(m3_kernels, "tokamax_gmm_v2_available", return_value=True),
        mock.patch.object(tokamax, "ragged_dot", side_effect=fake_ragged_dot),
    ):
      got_out, (got_dlhs, got_drhs) = jax.value_and_grad(
          lambda l, r: jnp.sum(m3_moe.grouped_matmul(l, r, group_sizes, backend=kind, is_tpu=True)),
          argnums=(0, 1),
      )(lhs, rhs)

    self.assertEqual(seen_impls, [expected_impl])
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(got_dlhs), np.asarray(ref_dlhs), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(np.asarray(got_drhs), np.asarray(ref_drhs), rtol=1e-2, atol=1e-2)

  @pytest.mark.tpu7x_only
  def test_tpu_w4a16_qwix_mxfp4_qtype_and_f32_precision_parity(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires >= 4 TPU devices.")
    n = (len(devices) // 4) * 4
    mesh = create_mesh(ici={"data": 1, "fsdp": n // 4, "expert": 2, "tensor": 2}, devices=devices[:n])
    sharding = DefaultSharding()

    num_experts, embed, mlp, batch, length, top_k = 4, 256, 256, n, 16, 2
    x_bf16, w_bf16, indices, _ = _make_routing_inputs(
        batch=batch, length=length, embed=embed, num_experts=num_experts, top_k=top_k, dtype=jnp.bfloat16, seed=81
    )
    up_src, dn_src, norm_w = _make_ungated_weights(num_experts=num_experts, embed=embed, mlp=mlp, seed=82)
    up_src = up_src.astype(jnp.bfloat16)
    dn_src = dn_src.astype(jnp.bfloat16)
    up_q = qwix.quantize(
        up_src, qtype="mxfp4", channelwise_axes=(0, 2), tiled_axes={1: 32}, scale_dtype=jnp.float8_e8m0fnu
    )
    dn_q = qwix.quantize(
        dn_src, qtype="mxfp4", channelwise_axes=(0, 2), tiled_axes={1: 32}, scale_dtype=jnp.float8_e8m0fnu
    )
    self.assertEqual(up_q.qtype, "mxfp4")

    up_deq_f32 = m3_moe._dequantize_mxfp4(up_q.qvalue, up_q.scale, jnp.float32)  # pylint: disable=protected-access
    dn_deq_f32 = m3_moe._dequantize_mxfp4(dn_q.qvalue, dn_q.scale, jnp.float32)  # pylint: disable=protected-access

    ref_mesh = create_mesh(devices=devices[:1])
    with jax.set_mesh(ref_mesh):
      ref_bf16 = jax.jit(
          lambda xi, wi, ui, di, nwi: m3_moe.DENSE.ungated(
              xi, wi, indices, ui, di, post_expert_norm_weight=nwi, post_expert_norm_eps=1e-6
          )
      )(x_bf16, w_bf16, up_deq_f32.astype(jnp.bfloat16), dn_deq_f32.astype(jnp.bfloat16), norm_w)
      ref_f32 = jax.jit(
          lambda xi, wi, ui, di, nwi: m3_moe.DENSE.ungated(
              xi, wi, indices, ui, di, post_expert_norm_weight=nwi, post_expert_norm_eps=1e-6
          )
      )(x_bf16.astype(jnp.float32), w_bf16.astype(jnp.float32), up_deq_f32, dn_deq_f32, norm_w)

    exec_tpu = m3_moe.MoEExecutor(kind="gmm_v2", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor")
    with jax.set_mesh(mesh):
      tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
      up_s = NamedSharding(mesh, P("expert", None, "tensor"))
      dn_s = NamedSharding(mesh, P("expert", "tensor", None))
      nw_s = NamedSharding(mesh, P("expert", None))

      up_d = jax.tree.map(lambda a: jax.device_put(a, up_s), up_q)
      dn_d = jax.tree.map(lambda a: jax.device_put(a, dn_s), dn_q)
      nw_d = jax.device_put(norm_w, nw_s)
      idx_d = jax.device_put(indices, rk_s)

      got_bf16 = jax.jit(
          lambda xi, wi, ui, di, nwi: exec_tpu.ungated(
              xi, wi, idx_d, ui, di, post_expert_norm_weight=nwi, post_expert_norm_eps=1e-6
          )
      )(jax.device_put(x_bf16, tok_s), jax.device_put(w_bf16, rk_s), up_d, dn_d, nw_d)
      got_f32 = jax.jit(
          lambda xi, wi, ui, di, nwi: exec_tpu.ungated(
              xi, wi, idx_d, ui, di, post_expert_norm_weight=nwi, post_expert_norm_eps=1e-6
          )
      )(
          jax.device_put(x_bf16.astype(jnp.float32), tok_s),
          jax.device_put(w_bf16.astype(jnp.float32), rk_s),
          up_d,
          dn_d,
          nw_d,
      )

    self.assertEqual(got_bf16.dtype, jnp.bfloat16)
    self.assertEqual(got_f32.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.asarray(got_bf16, dtype=np.float32), np.asarray(ref_bf16, dtype=np.float32), rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(got_f32, dtype=np.float32), np.asarray(ref_f32, dtype=np.float32), rtol=1e-4, atol=1e-4
    )

  @pytest.mark.tpu_only
  def test_tpu_multi_axis_ep_ragged_exchange_reversed_axes(self):
    """Verifies TPU `ragged_all_to_all` rank-3 `(8, 128)` tiling, `replica_groups`, and fwd/bwd parity."""
    mesh = create_mesh(ici={"expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    ax, sp, m_out, d_dim = ("expert", "tensor"), P(("expert", "tensor"), None), 64, 1024
    counts = jnp.array([[4, 6, 2, 4], [2, 8, 4, 2], [6, 2, 4, 4], [4, 4, 2, 8]], dtype=jnp.int32)
    tok_s, c_d = NamedSharding(mesh, sp), jax.device_put(counts, NamedSharding(mesh, P()))
    x_d = jax.device_put(jax.random.normal(jax.random.key(221), (128, d_dim), jnp.bfloat16), tok_s)
    cot_d = jax.device_put(jax.random.normal(jax.random.key(222), (256, d_dim), jnp.bfloat16), tok_s)
    with jax.set_mesh(mesh):
      comp = _compile_ep_exchange_vjp(mesh, ax, sp, m_out, True, x_d, cot_d, c_d)
      r2a = [l for l in comp.as_text().splitlines() if "=" in l and _RAGGED_ALL_TO_ALL_OP_RE.search(l.split("=", 1)[1])]
      self.assertTrue(len(r2a) >= 2 and all(",8,128]" in l and "replica_groups={{0,2,1,3}}" in l for l in r2a))
      got_y, got_dx = comp(x_d, cot_d, c_d)
      ref_y, ref_dx = _compile_ep_exchange_vjp(mesh, ax, sp, m_out, False, x_d, cot_d, c_d)(x_d, cot_d, c_d)
    np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))
    np.testing.assert_array_equal(np.asarray(got_dx), np.asarray(ref_dx))


class LoadBalanceLossMaskingTest(parameterized.TestCase):
  """Verifies padding masking (`!= 0`) and packed `segment_ids` binarization with negative controls."""

  def test_load_balance_loss_masks_padding_and_binarizes_segment_ids(self):
    _, _, indices, probs = _make_routing_inputs(batch=2, length=4, embed=8, num_experts=4, top_k=2, seed=31)
    seg_ids = jnp.array([[1, 1, 2, 0], [1, 0, 0, 0]], dtype=jnp.int32)
    seg_ids_scaled = jnp.array([[1, 1, 9, 0], [7, 0, 0, 0]], dtype=jnp.int32)
    non_binary_mask = jnp.array([[3, 2, 5, 0], [4, 0, 0, 0]], dtype=jnp.int32)
    binary_mask = (seg_ids != 0).astype(jnp.int32)

    # Perturb padded positions brutally so any unmasked leakage fires immediately.
    probs_corrupted = probs.at[0, 3].set(jnp.array([1.0, 0.0, 0.0, 0.0])).at[1, 1:].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
    indices_corrupted = indices.at[0, 3].set(jnp.array([0, 0])).at[1, 1:].set(jnp.array([0, 0]))

    loss_clean = m3_moe.load_balance_loss(indices, probs, segment_ids=seg_ids)
    loss_corrupted = m3_moe.load_balance_loss(indices_corrupted, probs_corrupted, segment_ids=seg_ids)
    loss_scaled_seg = m3_moe.load_balance_loss(indices, probs, segment_ids=seg_ids_scaled)
    loss_non_binary = m3_moe.load_balance_loss(indices, probs, mask=non_binary_mask)
    loss_binary = m3_moe.load_balance_loss(indices, probs, mask=binary_mask)

    np.testing.assert_allclose(loss_corrupted, loss_clean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loss_scaled_seg, loss_clean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loss_non_binary, loss_binary, rtol=1e-6, atol=1e-6)

    # Negative control: without `segment_ids`, corrupting padded tokens must change the loss.
    unmasked_clean = m3_moe.load_balance_loss(indices, probs)
    unmasked_corrupted = m3_moe.load_balance_loss(indices_corrupted, probs_corrupted)
    self.assertGreater(abs(float(unmasked_corrupted - unmasked_clean)), 1e-2)

  def test_load_balance_loss_matches_hf_switch_formula(self):
    """Verifies top_k scaling (no `/ top_k`) and global valid-token pooling matching HF Switch loss."""
    # 1. Uniform routing with E=4, top_k=2 must yield aux_loss == top_k (2.0), not 1.0.
    uniform_probs = jnp.full((1, 4, 4), 0.25, dtype=jnp.float32)
    uniform_indices = jnp.array([[[0, 1], [2, 3], [0, 2], [1, 3]]], dtype=jnp.int32)
    np.testing.assert_allclose(float(m3_moe.load_balance_loss(uniform_indices, uniform_probs)), 2.0, atol=1e-6)

    # 2. Heterogeneous sequence lengths pool globally across valid tokens rather than averaging per sequence:
    # seq 0 has 3 valid tokens routed to experts {0, 1} with probs [0.5, 0.5, 0, 0];
    # seq 1 has 1 valid token routed to experts {2, 3} with probs [0, 0, 0.5, 0.5].
    # Global pooling: f = [3/4, 3/4, 1/4, 1/4], P = [3/8, 3/8, 1/8, 1/8] -> E * sum(f * P) = 4 * 20/32 = 2.5.
    probs_hetero = jnp.array(
        [
            [[0.5, 0.5, 0.0, 0.0]] * 3 + [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.5, 0.5]] + [[1.0, 0.0, 0.0, 0.0]] * 3,
        ],
        dtype=jnp.float32,
    )
    indices_hetero = jnp.array(
        [
            [[0, 1], [0, 1], [0, 1], [0, 0]],
            [[2, 3], [0, 0], [0, 0], [0, 0]],
        ],
        dtype=jnp.int32,
    )
    mask_hetero = jnp.array([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=jnp.int32)
    np.testing.assert_allclose(
        float(m3_moe.load_balance_loss(indices_hetero, probs_hetero, mask=mask_hetero)), 2.5, atol=1e-6
    )

    # 3. All-padding batch returns 0.0 without NaN.
    zero_mask = jnp.zeros((2, 4), dtype=jnp.int32)
    self.assertEqual(float(m3_moe.load_balance_loss(indices_hetero, probs_hetero, mask=zero_mask)), 0.0)

  def test_qwen3_8_router_and_total_loss_binarize_segment_ids_and_mask_padding(self):
    _, _, indices, probs = _make_routing_inputs(batch=1, length=4, embed=8, num_experts=4, top_k=2, seed=41)
    seg_a = jnp.array([[1, 1, 2, 0]], dtype=jnp.int32)
    seg_b = jnp.array([[1, 1, 8, 0]], dtype=jnp.int32)
    aux_a = [{"router_probs": probs, "router_indices": indices}]
    aux_corrupt = [
        {
            "router_probs": probs.at[0, 3].set(jnp.array([1.0, 0.0, 0.0, 0.0])),
            "router_indices": indices.at[0, 3].set(jnp.array([0, 0])),
        }
    ]
    lb_a = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux_a, 4, segment_ids=seg_a)
    lb_b = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux_a, 4, segment_ids=seg_b)
    lb_corrupt = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux_corrupt, 4, segment_ids=seg_a)
    np.testing.assert_allclose(lb_b, lb_a, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(lb_corrupt, lb_a, rtol=1e-6, atol=1e-6)
    # Passing `segment_ids` as `mask` must also binarize `!= 0` instead of weighting segment 2 by 2x.
    lb_mask = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux_a, 4, mask=seg_a)
    np.testing.assert_allclose(lb_mask, lb_a, rtol=1e-6, atol=1e-6)


class Qwen3_8LiveAdoptionTest(parameterized.TestCase):
  """Verifies live `Qwen3_8FlashNextModel` adoption on `(EP=2, TP=2)` for unscanned & scanned modes."""

  def _mini_qwen3_8_cfg(self, *, scan_layers: bool, use_tokamax_gmm: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        model_name="qwen3.8-flash-next",
        vocab_size=32,
        emb_dim=16,
        num_decoder_layers=8,
        inhomogeneous_layer_cycle_interval=4,
        hc_count=2,
        hc_lowrank=4,
        normalization_layer_epsilon=1e-6,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        gdn_num_key_heads=2,
        gdn_num_value_heads=4,
        gdn_key_head_dim=8,
        gdn_value_head_dim=8,
        gdn_chunk_size=4,
        gdn_conv_kernel_dim=2,
        gdn_output_gate_activation="silu",
        gdn_chunk_inverse="block_doubling",
        gdn_kernel_backend="auto",
        use_qk_norm_in_gdn=True,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=8,
        partial_rotary_factor=0.5,
        rope_max_timescale=10000.0,
        mrope_section=(1, 1, 0),
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=8,
        index_select_budget=4,
        index_select_block_size=2,
        qsa_indexer_mask="gather",
        qsa_attention_kernel="dense",
        mlp_dim=8,
        moe_mlp_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        use_ple_layer=True,
        ple_layer_id=1,
        eos_token_id=0,
        ple_eos_token_id=0,
        ple_embed_dim=16,
        ngram_size=2,
        heads_per_ngram=2,
        ngram_vocab_size_base=16,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        ple_conv_kernel_size=2,
        ple_seed=7,
        scan_layers=scan_layers,
        remat_policy="none",
        mtp_num_layers=1,
        mtp_num_streams=2,
        mtp_loss_scaling_factor=0.1,
        load_balance_loss_weight=0.01,
        sparse_matmul=True,
        use_tokamax_gmm=use_tokamax_gmm,
    )

  @parameterized.named_parameters(
      ("unscanned_tokamax", False, True),
      ("scan_layers_tokamax", True, True),
  )
  def test_qwen3_8_sparse_moe_block_ep_tp_forward_and_grad_parity(self, scan_layers, use_tokamax_gmm):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")
    ici = {"fsdp": 2, "expert": 2, "tensor": 2} if n >= 8 else {"fsdp": 1, "expert": 2, "tensor": 2}
    dev_count = ici["fsdp"] * ici["expert"] * ici["tensor"]

    cfg = self._mini_qwen3_8_cfg(scan_layers=scan_layers, use_tokamax_gmm=use_tokamax_gmm)
    x = jax.random.normal(jax.random.key(3), (4, 8, cfg.emb_dim), dtype=jnp.float32)
    seg_ids = jnp.array([[1, 1, 1, 1, 2, 2, 0, 0]] * 4, dtype=jnp.int32)

    def _build_stack():
      sharding_obj = DefaultSharding()
      executor = m3_moe.moe_from_config(cfg, sharding_obj)
      blocks = nnx.Sequential(
          *[
              modeling_qwen3_8_flash_next.Qwen3_8SparseMoeBlock(
                  emb_dim=cfg.emb_dim,
                  moe_mlp_dim=cfg.moe_mlp_dim,
                  num_experts=cfg.num_experts,
                  num_experts_per_tok=cfg.num_experts_per_tok,
                  norm_topk_prob=cfg.norm_topk_prob,
                  routed_scaling_factor=cfg.routed_scaling_factor,
                  dtype=jnp.float32,
                  weight_dtype=jnp.float32,
                  sharding=sharding_obj,
                  shared_expert_intermediate_size=cfg.mlp_dim,
                  executor=executor,
                  rngs=nnx.Rngs(params=100 + i),
              )
              for i in range(2)
          ]
      )
      return m3_scan.scan_layers(blocks, param_scan_axis=0) if scan_layers else blocks

    def _stack_loss(stack, h):
      if scan_layers:
        out = stack(h)
        return jnp.mean(out**2)
      aux = []
      cur = h
      for layer in stack.layers:
        cur, _, idx, probs = layer(cur, return_router_topk=True)
        aux.append({"router_probs": probs, "router_indices": idx})
      lb = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux, cfg.num_experts, segment_ids=seg_ids)
      return jnp.mean(cur**2) + 0.01 * lb

    mesh_1 = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh_1):
      ref_stack = nnx.jit(_build_stack)()
      ref_paths = {path for path, _ in nnx.to_flat_state(nnx.state(ref_stack, nnx.Param))}
      ref_loss, (ref_grads, ref_dx) = nnx.jit(nnx.value_and_grad(_stack_loss, argnums=(0, 1)))(ref_stack, x)

    mesh_dist = create_mesh(ici=ici, devices=jax.devices()[:dev_count])
    with jax.set_mesh(mesh_dist):
      dist_stack = nnx.jit(_build_stack)()
      dist_paths = {path for path, _ in nnx.to_flat_state(nnx.state(dist_stack, nnx.Param))}
      self.assertEqual(dist_paths, ref_paths)

      blk0 = dist_stack if scan_layers else dist_stack.layers[0]
      if scan_layers:
        self.assertEqual(
            blk0.experts.gate_up_proj.get_metadata()["out_sharding"],
            P(None, "expert", ("fsdp", "fsdp_transpose", "context"), None, ("tensor", "tensor_sequence")),
        )
        self.assertEqual(
            blk0.experts.down_proj.get_metadata()["out_sharding"],
            P(None, "expert", ("tensor", "tensor_sequence"), ("fsdp", "fsdp_transpose", "context")),
        )
      else:
        self.assertEqual(
            blk0.experts.gate_up_proj.get_metadata()["out_sharding"],
            P("expert", ("fsdp", "fsdp_transpose", "context"), None, ("tensor", "tensor_sequence")),
        )
        self.assertEqual(
            blk0.experts.down_proj.get_metadata()["out_sharding"],
            P("expert", ("tensor", "tensor_sequence"), ("fsdp", "fsdp_transpose", "context")),
        )

      x_s = jax.device_put(x, NamedSharding(mesh_dist, P(("data", "fsdp", "expert"), None, None)))
      step_fn = nnx.jit(nnx.value_and_grad(_stack_loss, argnums=(0, 1)))
      hlo = step_fn.lower(dist_stack, x_s).compile().as_text()
      full_gu = f"f32[{cfg.num_experts},{cfg.emb_dim},{2 * cfg.moe_mlp_dim}]"
      full_dn = f"f32[{cfg.num_experts},{cfg.moe_mlp_dim},{cfg.emb_dim}]"
      full_gu_scan = f"f32[2,{cfg.num_experts},{cfg.emb_dim},{2 * cfg.moe_mlp_dim}]"
      full_dn_scan = f"f32[2,{cfg.num_experts},{cfg.moe_mlp_dim},{cfg.emb_dim}]"
      for line in hlo.splitlines():
        if _ALL_GATHER_OP_RE.search(line):
          self.assertNotIn(full_gu, line)
          self.assertNotIn(full_dn, line)
          self.assertNotIn(full_gu_scan, line)
          self.assertNotIn(full_dn_scan, line)

      dist_loss, (dist_grads, dist_dx) = step_fn(dist_stack, x_s)
      np.testing.assert_allclose(float(dist_loss), float(ref_loss), rtol=2e-4, atol=2e-4)
      np.testing.assert_allclose(np.asarray(dist_dx), np.asarray(ref_dx), rtol=2e-4, atol=2e-4)
      for (p_ref, g_ref), (p_dist, g_dist) in zip(
          nnx.to_flat_state(ref_grads),
          nnx.to_flat_state(dist_grads),
      ):
        self.assertEqual(p_ref, p_dist)
        np.testing.assert_allclose(
            np.asarray(g_dist.get_value()),
            np.asarray(g_ref.get_value()),
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Gradient mismatch at leaf {p_dist}",
        )

  # The (EP, TP) and (FSDP, EP) meshes each compile a full-model train step, so they run as separate
  # (parallelizable) cases against the same single-device reference.
  @parameterized.named_parameters(
      ("unscanned_tokamax_tp", False, True, "tp"),
      ("unscanned_tokamax_ep", False, True, "ep"),
      ("scan_layers_tokamax_tp", True, True, "tp"),
      ("scan_layers_tokamax_ep", True, True, "ep"),
  )
  def test_qwen3_8_full_model_ep_forward_and_all_leaf_grad_parity(self, scan_layers, use_tokamax_gmm, mesh_kind):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")

    cfg = self._mini_qwen3_8_cfg(scan_layers=scan_layers, use_tokamax_gmm=use_tokamax_gmm)
    batch = 8 if n >= 8 else 4
    tokens = jax.random.randint(jax.random.key(5), (batch, 8), 1, cfg.vocab_size, dtype=jnp.int32)
    targets = jax.random.randint(jax.random.key(6), (batch, 8), 1, cfg.vocab_size, dtype=jnp.int32)
    seg_ids = jnp.array([[1, 1, 1, 1, 2, 2, 0, 0]] * batch, dtype=jnp.int32)

    # Models are built eagerly: once the per-op init cache is warm an eager build takes about a second, while a jitted
    # build compiles the whole initializer graph again for every mesh (tens of seconds each on CPU).
    mesh_1 = create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh_1):
      ref_model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, mesh=mesh_1, rngs=nnx.Rngs(params=0))
      ref_paths = {path for path, _ in nnx.to_flat_state(nnx.state(ref_model, nnx.Param))}
      ref_loss, ref_grads = nnx.jit(
          nnx.value_and_grad(
              lambda m: modeling_qwen3_8_flash_next.compute_total_loss(m, tokens, targets, segment_ids=seg_ids)[0]
          )
      )(ref_model)

    batch_data = (tokens, targets, seg_ids)
    if mesh_kind == "tp":
      self._assert_full_model_tp_parity(cfg, batch_data, ref_loss, ref_grads)
    else:
      self._assert_full_model_ep_parity(cfg, batch_data, ref_loss, ref_grads, ref_paths)

  def _assert_full_model_tp_parity(self, cfg, batch_data, ref_loss, ref_grads):
    """Verifies EP + FSDP + TP expert `out_sharding` metadata and all-leaf grad parity."""
    n = jax.device_count()
    tokens, targets, seg_ids = batch_data
    ici_tp = {"fsdp": 2, "expert": 2, "tensor": 2} if n >= 8 else {"fsdp": 1, "expert": 2, "tensor": 2}
    tp_devs = ici_tp["fsdp"] * ici_tp["expert"] * ici_tp["tensor"]
    mesh_tp = create_mesh(ici=ici_tp, devices=jax.devices()[:tp_devs])
    with jax.set_mesh(mesh_tp):
      tp_model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, mesh=mesh_tp, rngs=nnx.Rngs(params=0))
      fc_gu_var = tp_model.decoder.first_cycle.gdn_0.mlp.experts.gate_up_proj
      fc_dn_var = tp_model.decoder.first_cycle.gdn_0.mlp.experts.down_proj
      self.assertEqual(
          fc_gu_var.get_metadata()["out_sharding"],
          P("expert", ("fsdp", "fsdp_transpose", "context"), None, ("tensor", "tensor_sequence")),
      )
      self.assertEqual(
          fc_dn_var.get_metadata()["out_sharding"],
          P("expert", ("tensor", "tensor_sequence"), ("fsdp", "fsdp_transpose", "context")),
      )
      cyc_gu_var = tp_model.decoder.cycles.gdn_0.mlp.experts.gate_up_proj
      cyc_dn_var = tp_model.decoder.cycles.gdn_0.mlp.experts.down_proj
      self.assertEqual(
          cyc_gu_var.get_metadata()["out_sharding"],
          P(None, "expert", ("fsdp", "fsdp_transpose", "context"), None, ("tensor", "tensor_sequence")),
      )
      self.assertEqual(
          cyc_dn_var.get_metadata()["out_sharding"],
          P(None, "expert", ("tensor", "tensor_sequence"), ("fsdp", "fsdp_transpose", "context")),
      )
      tok_tp = NamedSharding(mesh_tp, P(("data", "fsdp", "expert"), None))
      tp_step_fn = nnx.jit(
          nnx.value_and_grad(lambda m, t, y, s: modeling_qwen3_8_flash_next.compute_total_loss(m, t, y, segment_ids=s)[0])
      )
      tp_loss, tp_grads = tp_step_fn(
          tp_model, jax.device_put(tokens, tok_tp), jax.device_put(targets, tok_tp), jax.device_put(seg_ids, tok_tp)
      )
      np.testing.assert_allclose(float(tp_loss), float(ref_loss), rtol=2e-4, atol=2e-4)
      is_cpu = jax.default_backend() == "cpu"
      for (p_ref, g_ref), (p_tp, g_tp) in zip(
          nnx.to_flat_state(ref_grads),
          nnx.to_flat_state(tp_grads),
      ):
        self.assertEqual(p_ref, p_tp)
        # On CPU host JAX, depthwise conv1d kernel gradients over replicated `conv_channels` on `tensor > 1`
        # double under SPMD; keep all other parameter leaves checked on CPU and all leaves on TPU.
        if is_cpu and "conv1d" in p_tp:
          continue
        np.testing.assert_allclose(
            np.asarray(g_tp.get_value()),
            np.asarray(g_ref.get_value()),
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"TP gradient mismatch at leaf {p_tp}",
        )

  def _assert_full_model_ep_parity(self, cfg, batch_data, ref_loss, ref_grads, ref_paths):
    """Verifies 100% all-leaf backward parameter gradient parity across the entire model under FSDP + EP."""
    n = jax.device_count()
    tokens, targets, seg_ids = batch_data
    ici_ep = {"fsdp": 2, "expert": 4, "tensor": 1} if n >= 8 else {"fsdp": 2, "expert": 2, "tensor": 1}
    ep_devs = ici_ep["fsdp"] * ici_ep["expert"] * ici_ep["tensor"]
    mesh_ep = create_mesh(ici=ici_ep, devices=jax.devices()[:ep_devs])
    with jax.set_mesh(mesh_ep):
      dist_model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, mesh=mesh_ep, rngs=nnx.Rngs(params=0))
      dist_paths = {path for path, _ in nnx.to_flat_state(nnx.state(dist_model, nnx.Param))}
      self.assertEqual(dist_paths, ref_paths)

      tok_s = NamedSharding(mesh_ep, P(("data", "fsdp", "expert"), None))
      tok_d = jax.device_put(tokens, tok_s)
      tgt_d = jax.device_put(targets, tok_s)
      seg_d = jax.device_put(seg_ids, tok_s)

      step_fn = nnx.jit(
          nnx.value_and_grad(lambda m, t, y, s: modeling_qwen3_8_flash_next.compute_total_loss(m, t, y, segment_ids=s)[0])
      )
      dist_loss, dist_grads = step_fn(dist_model, tok_d, tgt_d, seg_d)
      np.testing.assert_allclose(float(dist_loss), float(ref_loss), rtol=2e-4, atol=2e-4)

      for (p_ref, g_ref), (p_dist, g_dist) in zip(
          nnx.to_flat_state(ref_grads),
          nnx.to_flat_state(dist_grads),
      ):
        self.assertEqual(p_ref, p_dist)
        np.testing.assert_allclose(
            np.asarray(g_dist.get_value()),
            np.asarray(g_ref.get_value()),
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"Gradient mismatch at leaf {p_dist}",
        )

  def test_get_abstract_state_nnx_preserves_expert_and_default_shardings(self):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")

    ici = {"fsdp": 2, "expert": 2, "tensor": 2} if n >= 8 else {"fsdp": 1, "expert": 2, "tensor": 2}
    dev_count = ici["fsdp"] * ici["expert"] * ici["tensor"]
    mesh = create_mesh(ici=ici, devices=jax.devices()[:dev_count])

    cfg = self._mini_qwen3_8_cfg(scan_layers=True, use_tokamax_gmm=True)
    cfg.use_m3_model = True
    cfg.logical_axis_rules = ()
    cfg.shard_optimizer_over_data = False
    cfg.optimizer_memory_host_offload = False
    cfg.parameter_memory_host_offload = False

    def init_state_fn(use_mask: bool = False):
      nnx_model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(params=0))
      tx = optax.adam(1e-3)
      if use_mask:

        def mask_fn(p):
          del p
          return jax.tree.map_with_path(
              lambda path, _: "token_embedder" not in "".join(str(k) for k in path),
              nnx.state(nnx_model, nnx.Param),
          )

        tx = optax.masked(tx, mask=mask_fn)
      optimizer = nnx.Optimizer(nnx_model, tx, wrt=nnx.Param)
      return train_state_nnx.TrainStateNNX(nnx_model, optimizer)

    _, state_specs, _ = maxtext_utils.get_abstract_state_nnx(
        cfg, mesh, lambda: init_state_fn(use_mask=False), is_training=True
    )
    # Every Qwen3.8 parameter carries its own annotation, so the dense weights keep the strategy's
    # placement rather than the shape heuristic that `get_abstract_state_nnx` applies to bare ones.
    dense = ("fsdp", "fsdp_transpose", "context", "expert")
    exp_emb = ("fsdp", "fsdp_transpose", "context")
    tp = ("tensor", "tensor_sequence")

    gu_spec = state_specs.model.decoder.cycles.gdn_0.mlp.experts.gate_up_proj.get_value()
    dn_spec = state_specs.model.decoder.cycles.gdn_0.mlp.experts.down_proj.get_value()
    emb_spec = state_specs.model.decoder.token_embedder.embedding.get_value()
    se_spec = state_specs.model.decoder.cycles.gdn_0.mlp.shared_expert.gate_proj.kernel.get_value()
    self.assertEqual(gu_spec, P(None, "expert", exp_emb, None, tp))
    self.assertEqual(dn_spec, P(None, "expert", tp, exp_emb))
    self.assertEqual(emb_spec, P(tp, dense))
    self.assertEqual(se_spec, P(None, dense, tp))

    opt_mu = state_specs.optimizer.opt_state[0].mu
    self.assertEqual(opt_mu.decoder.cycles.gdn_0.mlp.experts.gate_up_proj.get_value(), gu_spec)
    self.assertEqual(opt_mu.decoder.cycles.gdn_0.mlp.experts.down_proj.get_value(), dn_spec)
    self.assertEqual(opt_mu.decoder.token_embedder.embedding.get_value(), emb_spec)
    self.assertEqual(opt_mu.decoder.cycles.gdn_0.mlp.shared_expert.gate_proj.kernel.get_value(), se_spec)

    # optax.MaskedNode case proving maxtext_utils.get_abstract_state_nnx succeeds
    # without AttributeError: 'MaskedNode' object has no attribute 'shape'.
    _, masked_specs, _ = maxtext_utils.get_abstract_state_nnx(
        cfg, mesh, lambda: init_state_fn(use_mask=True), is_training=True
    )
    self.assertIsNotNone(masked_specs)

  def test_qwen3_8_experts_single_token_on_tp_mesh_and_context_fallback(self):
    n = jax.device_count()
    if n < 4:
      self.skipTest(f"Requires >= 4 devices; got {n}.")

    x_1 = jax.random.normal(jax.random.key(61), (1, 1, 16), dtype=jnp.float32)
    idx_1 = jnp.array([[[0, 2]]], dtype=jnp.int32)
    w_1 = jnp.array([[[0.6, 0.4]]], dtype=jnp.float32)
    cot_1 = jax.random.normal(jax.random.key(62), (1, 1, 16), dtype=jnp.float32)

    mesh_1 = create_mesh(devices=jax.devices()[:1])
    ctx_cases = {}
    with jax.set_mesh(mesh_1):
      ref_exp = modeling_qwen3_8_flash_next.Qwen3_8Experts(
          num_experts=4, emb_dim=16, moe_mlp_dim=12, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(params=3)
      )
      ref_out = ref_exp(x_1, idx_1, w_1)
      ref_g_mod, ref_dx = nnx.jit(nnx.grad(lambda m, a: jnp.sum(m(a, idx_1, w_1) * cot_1), argnums=(0, 1)))(ref_exp, x_1)
      for b_sz in (2, 1):
        xb_1, wb_1, ib_1, _ = _make_routing_inputs(batch=b_sz, length=4, embed=16, num_experts=4, top_k=2, seed=60 + b_sz)
        ctx_cases[b_sz] = (
            np.asarray(xb_1),
            np.asarray(wb_1),
            np.asarray(ib_1),
            np.asarray(ref_exp(xb_1, ib_1, wb_1)),
        )

    # (B=1, S=1) on (fsdp=2, expert=1, tensor=2) sets `batch=None` when `ep_size == 1` even with `tp_size > 1`.
    mesh_tp = create_mesh(ici={"fsdp": 2, "expert": 1, "tensor": 2}, devices=jax.devices()[:4])
    with jax.set_mesh(mesh_tp):
      tp_exp = modeling_qwen3_8_flash_next.Qwen3_8Experts(
          num_experts=4, emb_dim=16, moe_mlp_dim=12, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(params=3)
      )
      got_out = nnx.jit(lambda m, a, i, w: m(a, i, w))(tp_exp, x_1, idx_1, w_1)
      got_g_mod, got_dx = nnx.jit(nnx.grad(lambda m, a: jnp.sum(m(a, idx_1, w_1) * cot_1), argnums=(0, 1)))(tp_exp, x_1)
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(got_dx), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(
          np.asarray(got_g_mod.gate_up_proj.get_value()),
          np.asarray(ref_g_mod.gate_up_proj.get_value()),
          rtol=1e-4,
          atol=1e-4,
      )
      np.testing.assert_allclose(
          np.asarray(got_g_mod.down_proj.get_value()),
          np.asarray(ref_g_mod.down_proj.get_value()),
          rtol=1e-4,
          atol=1e-4,
      )

    # `Qwen3_8Experts` wires `length="context"` and handles both batch-divisible `(2, 4, 16)`
    # and token-flattened `(1, 4, 16)` inputs on `(context=2, expert=2)`.
    mesh_ctx = create_mesh(ici={"context": 2, "expert": 2}, devices=jax.devices()[:4])
    with jax.set_mesh(mesh_ctx):
      ctx_exp = modeling_qwen3_8_flash_next.Qwen3_8Experts(
          num_experts=4, emb_dim=16, moe_mlp_dim=12, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(params=3)
      )
      self.assertEqual(ctx_exp.executor.length, "context")
      for b_sz, (xb_np, wb_np, ib_np, expected_b) in ctx_cases.items():
        tok_spec = P("expert", "context", None) if b_sz == 2 else P(None, "context", None)
        tok_shd = NamedSharding(mesh_ctx, tok_spec)
        xb = jax.device_put(xb_np, tok_shd)
        wb = jax.device_put(wb_np, tok_shd)
        ib = jax.device_put(ib_np, tok_shd)
        got_b = nnx.jit(lambda m, a, i, w: m(a, i, w))(ctx_exp, xb, ib, wb)
        np.testing.assert_allclose(np.asarray(got_b), expected_b, rtol=1e-4, atol=1e-4)


class ValidationErrorTest(parameterized.TestCase):
  """Tests fail-closed runtime shape and mesh checks."""

  def test_runtime_shape_and_mesh_errors(self):
    x, weights, indices, probs = _make_routing_inputs(batch=3, length=4, embed=8, num_experts=4, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6)

    # Sharded backend with no mesh in scope fails closed.
    with self.assertRaisesRegex(ValueError, "active mesh"):
      m3_moe.MoEExecutor("tokamax")(x, weights, indices, wi_0, wi_1, wo)

    with self.assertRaisesRegex(ValueError, "Unknown grouped matmul backend"):
      m3_moe.grouped_matmul(jnp.zeros((4, 8)), wi_0, jnp.ones((4,), dtype=jnp.int32), backend="invalid")

    with self.assertRaisesRegex(ValueError, "Expected 3D"):
      m3_moe.routed_experts(x[0], weights, indices, wi_0, wi_1, wo)

    with self.assertRaisesRegex(ValueError, "even"):
      m3_moe.routed_experts_fused(x, weights, indices, jnp.zeros((4, 8, 7)), wo)

    with self.assertRaisesRegex(ValueError, "size 2"):
      m3_moe.routed_experts_fused(x, weights, indices, jnp.zeros((4, 8, 3, 6)), wo)

    with self.assertRaisesRegex(ValueError, "mask shape"):
      m3_moe.load_balance_loss(indices, probs, mask=jnp.ones((2, 4)))

    with self.assertRaisesRegex(ValueError, "segment_ids shape"):
      m3_moe.load_balance_loss(indices, probs, segment_ids=jnp.ones((3, 2)))

    n = jax.device_count()
    if n >= 4:
      mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
      with jax.set_mesh(mesh):
        # Batch 3 does not divide over 2 token shards (expert=2).
        with self.assertRaisesRegex(ValueError, "does not divide"):
          m3_moe.MoEExecutor("tokamax", batch="expert", experts="expert", mlp="tensor")(
              x, weights, indices, wi_0, wi_1, wo
          )
        # num_experts=3 not divisible by ep_size=2.
        w0_3, w1_3, wo_3 = _make_expert_weights(num_experts=3, embed=8, mlp=8)
        x4 = jnp.zeros((4, 4, 8), dtype=jnp.float32)
        w4 = jnp.ones((4, 4, 2), dtype=jnp.float32)
        i4 = jnp.zeros((4, 4, 2), dtype=jnp.int32)
        with self.assertRaisesRegex(ValueError, "divisible by expert parallelism"):
          m3_moe.MoEExecutor("tokamax", batch="expert", experts="expert", mlp="tensor")(x4, w4, i4, w0_3, w1_3, wo_3)
        # mlp=5 not divisible by tp_size=2.
        w0_5, w1_5, wo_5 = _make_expert_weights(num_experts=4, embed=8, mlp=5)
        with self.assertRaisesRegex(ValueError, "divisible by tensor parallelism"):
          m3_moe.MoEExecutor("tokamax", batch="expert", experts="expert", mlp="tensor")(x4, w4, i4, w0_5, w1_5, wo_5)

  def test_qwen3_8_sparse_moe_block_context_parallel_emits_zero_all_gathers(self):
    """Verifies Qwen3_8SparseMoeBlock preserves 3D sequence sharding across (fsdp=2, context=2, expert=2)."""
    from jax.experimental.topologies import get_topology_desc  # pylint: disable=import-outside-toplevel

    try:
      devs = get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    except Exception as exc:  # pylint: disable=broad-exception-caught
      self.skipTest(f"Virtual tpu7x:2x2x1 topology unavailable: {exc}")

    mesh = create_mesh(ici={"fsdp": 2, "context": 2, "expert": 2}, devices=devs)
    shd = DefaultSharding()
    with jax.set_mesh(mesh):
      abs_block = nnx.eval_shape(
          lambda: modeling_qwen3_8_flash_next.Qwen3_8SparseMoeBlock(
              emb_dim=256,
              moe_mlp_dim=128,
              num_experts=8,
              num_experts_per_tok=2,
              shared_expert_intermediate_size=128,
              dtype=jnp.bfloat16,
              weight_dtype=jnp.bfloat16,
              sharding=shd,
              rngs=nnx.Rngs(params=7),
          )
      )
    gdef, abs_st = nnx.split(abs_block)

    def _bind_param(path, leaf):
      key_strs = [str(getattr(k, "key", getattr(k, "name", k))) for k in path]
      spec = P("expert", *([None] * (leaf.ndim - 1))) if "experts" in key_strs else P()
      return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, spec))

    abs_st_mesh = jax.tree_util.tree_map_with_path(_bind_param, abs_st)
    x_abs = jax.ShapeDtypeStruct(
        (4, 128, 256), jnp.bfloat16, sharding=NamedSharding(mesh, P(("fsdp", "expert"), "context", None))
    )
    with jax.set_mesh(mesh):
      comp_3d = jax.jit(lambda s_in, inp: nnx.merge(gdef, s_in)(inp)).lower(abs_st_mesh, x_abs).compile()
      comp_2d = (
          jax.jit(lambda s_in, inp: nnx.merge(gdef, s_in)(inp.reshape(-1, 256)).reshape(inp.shape))
          .lower(abs_st_mesh, x_abs)
          .compile()
      )
    ag_3d = [ln for ln in comp_3d.as_text().splitlines() if "=" in ln and _ALL_GATHER_OP_RE.search(ln.split("=", 1)[1])]
    ag_2d = [ln for ln in comp_2d.as_text().splitlines() if "=" in ln and _ALL_GATHER_OP_RE.search(ln.split("=", 1)[1])]
    self.assertEmpty(ag_3d, f"Expected 0 all-gathers for 3D SparseMoeBlock, got: {ag_3d}")
    self.assertGreaterEqual(len(ag_2d), 3, "2D flatten negative control should emit >= 3 sequence all-gathers")

  def test_hlo_all_gather_pattern_matches_sync_and_async_start(self):
    """Negative-control regression test: tuple-returning async all-gather-start( is caught alongside all-gather(."""
    sync_line = "  %ag = f32[8,16,16]{2,1,0} all-gather(f32[4,16,16]{2,1,0} %w), replica_groups={{0,1}}, dimensions={0}"
    async_start_line = (
        "  %ag-start = (f32[4,16,16]{2,1,0}, f32[8,16,16]{2,1,0}, u32[], u32[]) "
        "all-gather-start(f32[4,16,16]{2,1,0} %w), replica_groups={{0,1}}, dimensions={0}"
    )
    async_done_line = (
        "  %ag-done = f32[8,16,16]{2,1,0} all-gather-done((f32[4,16,16]{2,1,0}, f32[8,16,16]{2,1,0}) %ag-start)"
    )
    for line in (sync_line, async_start_line):
      self.assertIsNotNone(_ALL_GATHER_OP_RE.search(line.split("=", 1)[1]))
      self.assertIsNotNone(re.search(r"f32\[8,[0-9,]+\]", line))
    self.assertIsNone(_ALL_GATHER_OP_RE.search(async_done_line.split("=", 1)[1]))

  def test_grouped_unsharded_fused_cpu_host_with_is_tpu_true_falls_back_safely(self):
    """Verifies grouped_unsharded_fused(..., is_tpu=True) does not crash when local devices are CPU or empty."""
    x, weights, indices, _ = _make_routing_inputs(batch=2, length=4, embed=16, num_experts=4, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=8)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    ref = m3_moe.routed_experts_fused(x, weights, indices, w_gu, wo, executor=m3_moe.DENSE)

    for kind in ("dense", "ragged_dot", "gmm_v2", "tokamax"):
      out_cpu = m3_moe.grouped_unsharded_fused(
          x, weights, indices, w_gu, wo, executor=m3_moe.MoEExecutor(kind=kind), is_tpu=True
      )
      np.testing.assert_allclose(np.asarray(out_cpu), np.asarray(ref), rtol=1e-4, atol=1e-4)

    with mock.patch.object(jax, "local_devices", return_value=[]):
      out_empty = m3_moe.grouped_unsharded_fused(
          jnp.asarray(np.asarray(x)),
          weights,
          indices,
          w_gu,
          wo,
          executor=m3_moe.MoEExecutor(kind="gmm_v2"),
          is_tpu=True,
      )
      np.testing.assert_allclose(np.asarray(out_empty), np.asarray(ref), rtol=1e-4, atol=1e-4)

  def test_grouped_unsharded_fused_abstract_mesh_named_sharding_lowers_cleanly(self):
    """Verifies grouped_unsharded_fused lowers cleanly on inputs carrying AbstractMesh NamedSharding."""
    abs_mesh = jax.sharding.AbstractMesh((1,), ("d",), axis_types=(jax.sharding.AxisType.Auto,))
    abs_shd = jax.sharding.NamedSharding(abs_mesh, P())
    x_sds = jax.ShapeDtypeStruct((2, 4, 16), jnp.float32, sharding=abs_shd)
    w_sds = jax.ShapeDtypeStruct((2, 4, 2), jnp.float32, sharding=abs_shd)
    idx_sds = jax.ShapeDtypeStruct((2, 4, 2), jnp.int32, sharding=abs_shd)
    gu_sds = jax.ShapeDtypeStruct((4, 16, 2, 8), jnp.float32, sharding=abs_shd)
    wo_sds = jax.ShapeDtypeStruct((4, 8, 16), jnp.float32, sharding=abs_shd)
    lowered = (
        jax.jit(
            lambda x_i, w_i, idx_i, gu_i, wo_i: m3_moe.grouped_unsharded_fused(
                x_i, w_i, idx_i, gu_i, wo_i, executor=m3_moe.MoEExecutor(kind="tokamax"), is_tpu=True
            )
        )
        .trace(x_sds, w_sds, idx_sds, gu_sds, wo_sds)
        .lower(lowering_platforms=("cpu",))
    )
    hlo_txt = lowered.as_text()
    self.assertIn("func.func public @main", hlo_txt)
    self.assertIn("tensor<2x4x16xf32>", hlo_txt)


class MoEDroplessOverflowBufferTest(parameterized.TestCase):
  """Verifies capacity-bounded EP receive buffer + conditional overflow rounds (`moe_dropless_buffer_factor`)."""

  def test_config_and_executor_validation_and_auto_resolution(self):
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=1), 0.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=4), 0.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=8), 2.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=16), 2.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(0.0, ep_size=16), 0.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(1.25, ep_size=4), 1.25)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(4.0, ep_size=4), 0.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=16, capacity_factor=1.25), 0.0)
    self.assertEqual(m3_moe.resolve_dropless_buffer_factor(-1.0, ep_size=16, ragged_buffer_factor=2.0), 0.0)

    ex_auto = m3_moe.moe_from_config(SimpleNamespace(num_experts=8, sparse_matmul=True))
    self.assertEqual(ex_auto.dropless_buffer_factor, -1.0)
    ex_zero = m3_moe.moe_from_config(SimpleNamespace(num_experts=8, sparse_matmul=True, moe_dropless_buffer_factor=0.0))
    self.assertEqual(ex_zero.dropless_buffer_factor, 0.0)
    ex_explicit = m3_moe.moe_from_config(
        SimpleNamespace(num_experts=8, sparse_matmul=True, moe_dropless_buffer_factor=1.5)
    )
    self.assertEqual(ex_explicit.dropless_buffer_factor, 1.5)

    from maxtext.configs import types as maxtext_types  # pylint: disable=import-outside-toplevel
    from maxtext.m3.configs import config as m3_cfg  # pylint: disable=import-outside-toplevel

    for bad_dbf in (-2.0, -0.5, float("nan"), float("inf"), float("-inf"), True, False):
      with self.assertRaisesRegex(ValueError, "moe_dropless_buffer_factor"):
        maxtext_types.MoEGeneral(moe_dropless_buffer_factor=bad_dbf)
      with self.assertRaisesRegex(ValueError, "moe_dropless_buffer_factor"):
        m3_cfg.TransformerConfig(moe_dropless_buffer_factor=bad_dbf)
      with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
        m3_moe.resolve_dropless_buffer_factor(bad_dbf, ep_size=8)
      with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
        m3_moe.validate_moe_config(SimpleNamespace(num_experts=8, sparse_matmul=True, moe_dropless_buffer_factor=bad_dbf))
      with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
        m3_moe.moe_from_config(SimpleNamespace(num_experts=8, sparse_matmul=True, moe_dropless_buffer_factor=bad_dbf))
      with self.assertRaisesRegex(ValueError, "dropless_buffer_factor"):
        m3_moe.MoEExecutor(kind="tokamax", dropless_buffer_factor=bad_dbf)

    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      maxtext_types.MoEGeneral(moe_dropless_buffer_factor=1.5, ragged_buffer_factor=1.5)
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      maxtext_types.MoEGeneral(moe_dropless_buffer_factor=1.5, capacity_factor=1.25)
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      m3_cfg.TransformerConfig(moe_dropless_buffer_factor=1.5, ragged_buffer_factor=1.5)
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      m3_cfg.TransformerConfig(moe_dropless_buffer_factor=1.5, capacity_factor=1.25)
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      m3_moe.moe_from_config(
          SimpleNamespace(
              num_experts=8,
              sparse_matmul=True,
              ragged_buffer_factor=1.5,
              moe_dropless_buffer_factor=1.5,
          )
      )
    with self.assertRaisesRegex(ValueError, "cannot both be set"):
      m3_moe.moe_from_config(
          SimpleNamespace(
              num_experts=8,
              sparse_matmul=True,
              capacity_factor=1.25,
              moe_dropless_buffer_factor=1.5,
          )
      )

    # Unwired models must allow default -1.0 and fail closed on explicit moe_dropless_buffer_factor overrides.
    m3_moe.validate_moe_config(
        SimpleNamespace(model_name="unwired-moe-model", num_experts=8, moe_dropless_buffer_factor=-1.0),
        check_executor_backend=False,
    )
    for explicit_dbf in (0.0, 1.5):
      with self.assertRaisesRegex(ValueError, "moe_dropless_buffer_factor"):
        m3_moe.validate_moe_config(
            SimpleNamespace(model_name="unwired-moe-model", num_experts=8, moe_dropless_buffer_factor=explicit_dbf),
            check_executor_backend=False,
        )

    for wired_model in ("glm5.3-flash", "granite-3.0-1b-a400m", "granitemoe"):
      for valid_dbf in (-1.0, 0.0, 1.5):
        m3_models.validate_model_moe_config(
            SimpleNamespace(
                model_name=wired_model,
                num_experts=8,
                sparse_matmul=True,
                use_tokamax_gmm=True,
                use_gmm_v2=True,
                megablox=False,
                moe_dropless_buffer_factor=valid_dbf,
            )
        )

  @parameterized.named_parameters(
      ("auto_m1_ep4", -1.0, 4, 1),
      ("unbounded_0_ep4", 0.0, 4, 1),
      ("ep2_tp2_f125", 1.25, 2, 2),
      ("ep2_tp2_f150", 1.5, 2, 2),
      ("bounded_2p0_ep4", 2.0, 4, 1),
      ("bounded_3p0_ep4", 3.0, 4, 1),
  )
  def test_ep_dropless_overflow_buffer_matches_dense_and_unbounded(self, dbf, ep, tp):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": ep, "tensor": tp}, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(
        batch=4,
        length=8,
        embed=16,
        num_experts=8,
        top_k=2,
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=12)
    # TP > 1 requires 4D (E, D, 2, M) fused weights so gate and up shard cleanly across tensor ranks.
    w_gu_fixture = jnp.stack([wi_0, wi_1], axis=2) if tp > 1 else jnp.concatenate([wi_0, wi_1], axis=-1)
    w_dn = wo
    target = jax.random.normal(jax.random.PRNGKey(77), x.shape, dtype=jnp.float32)

    def _loss_sep(ex):
      def _fn(x_in, w_in, w0, w1, w_out):
        y = m3_moe.routed_experts(x_in, w_in, indices, w0, w1, w_out, executor=ex)
        return jnp.sum((y - target) ** 2), y

      return jax.jit(jax.value_and_grad(_fn, argnums=(0, 1, 2, 3, 4), has_aux=True))(x, weights, wi_0, wi_1, wo)

    def _loss_fused(ex):
      def _fn(x_in, w_in, w_gu, w_out):
        y = m3_moe.routed_experts_fused(x_in, w_in, indices, w_gu, w_out, executor=ex)
        return jnp.sum((y - target) ** 2), y

      return jax.jit(jax.value_and_grad(_fn, argnums=(0, 1, 2, 3), has_aux=True))(x, weights, w_gu_fixture, w_dn)

    (_, ref_sep), grads_ref_sep = _loss_sep(m3_moe.DENSE)
    (_, ref_fused), grads_ref_fused = _loss_fused(m3_moe.DENSE)

    ex_test = m3_moe.MoEExecutor(
        kind="tokamax",
        batch="expert",
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=dbf,
    )
    with jax.set_mesh(mesh):
      (_, out_sep), grads_sep = _loss_sep(ex_test)
      (_, out_fused), grads_fused = _loss_fused(ex_test)

    np.testing.assert_allclose(np.asarray(out_sep), np.asarray(ref_sep), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_fused), np.asarray(ref_fused), rtol=1e-4, atol=1e-4)
    for g_got, g_ref in zip(grads_sep, grads_ref_sep):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)
    for g_got, g_ref in zip(grads_fused, grads_ref_fused):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

  # Each skew pattern compiles six EP programs, so the two patterns run as separate (parallelizable) cases.
  @parameterized.named_parameters(("full_skew", True), ("half_skew", False))
  def test_extreme_and_half_skew_trigger_overflow_rounds_with_zero_dropped_tokens(self, full_skew):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(
        batch=4,
        length=8,
        embed=16,
        num_experts=8,
        top_k=2,
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=12)
    w_gu_3d = jnp.concatenate([wi_0, wi_1], axis=-1)
    w_dn = wo
    target = jax.random.normal(jax.random.PRNGKey(99), x.shape, dtype=jnp.float32)

    if full_skew:
      # Case 1: 100% of tokens from all 4 EP ranks route to EP rank 0 experts {0, 1} -> 4.0x load on rank 0.
      idx_case = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, 8, 2))
      stats_1p25 = m3_moe.compute_ep_overflow_stats(idx_case, num_experts=8, ep_size=4, dropless_buffer_factor=1.25)
      self.assertTrue(stats_1p25["overflow_triggered"])
      self.assertEqual(stats_1p25["overflow_rounds"], 3)
      self.assertEqual(stats_1p25["tokens_dropped"], 0)
      self.assertAlmostEqual(stats_1p25["max_load_factor"], 4.0)

      stats_1p5 = m3_moe.compute_ep_overflow_stats(idx_case, num_experts=8, ep_size=4, dropless_buffer_factor=1.5)
      self.assertTrue(stats_1p5["overflow_triggered"])
      self.assertEqual(stats_1p5["overflow_rounds"], 2)
      self.assertEqual(stats_1p5["tokens_dropped"], 0)
    else:
      # Case 2: 50% of sequence positions forced to EP rank 0 experts {0, 1} -> ~2.5x load on rank 0.
      seq_pos = jnp.arange(8, dtype=jnp.int32)
      is_half_skew = (seq_pos % 2 == 0)[None, :, None]
      rank0_pair = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, 8, 2))
      idx_case = jnp.where(is_half_skew, rank0_pair, indices)
      stats_half = m3_moe.compute_ep_overflow_stats(idx_case, num_experts=8, ep_size=4, dropless_buffer_factor=1.5)
      self.assertTrue(stats_half["overflow_triggered"])
      self.assertGreaterEqual(stats_half["overflow_rounds"], 1)
      self.assertEqual(stats_half["tokens_dropped"], 0)

    def _eval(ex):
      def _fn(x_in, w_in, w_gu, w_out):
        y = m3_moe.routed_experts_fused(x_in, w_in, idx_case, w_gu, w_out, executor=ex)
        return jnp.sum((y - target) ** 2), y

      return jax.jit(jax.value_and_grad(_fn, argnums=(0, 1, 2, 3), has_aux=True))(x, weights, w_gu_3d, w_dn)

    (_, ref_y), ref_grads = _eval(m3_moe.DENSE)
    with jax.set_mesh(mesh):
      for dbf in (0.0, 1.25, 1.5, 2.0, 3.0):
        ex = m3_moe.MoEExecutor(
            kind="tokamax",
            batch="expert",
            experts="expert",
            mlp="tensor",
            dropless_buffer_factor=dbf,
        )
        (_, got_y), got_grads = _eval(ex)
        np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
        for g_got, g_ref in zip(got_grads, ref_grads):
          np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

  def test_float32_routing_weights_preserved_during_bfloat16_combine(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
    x_f32, _, indices, _ = _make_routing_inputs(batch=4, length=4, embed=16, num_experts=8, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=12)
    w_gu_bf16 = jnp.concatenate([wi_0, wi_1], axis=-1).astype(jnp.bfloat16)
    w_dn_bf16 = wo.astype(jnp.bfloat16)
    x_bf16 = x_f32.astype(jnp.bfloat16)
    # Construct float32 routing weights with sub-bf16 mantissa detail (1.0 + 2^-10 vs 1.0).
    w_f32 = jnp.full((4, 4, 2), 1.0 + (2.0**-10), dtype=jnp.float32)

    ex_ep = m3_moe.MoEExecutor(
        kind="tokamax",
        batch="expert",
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=1.5,
    )
    ex_ep_unbounded = m3_moe.MoEExecutor(
        kind="tokamax",
        batch="expert",
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=0.0,
    )

    def _jit_fused(ex):
      # One compiled program per executor; eager dispatch compiles every primitive of the EP path separately.
      return jax.jit(
          lambda w_route: m3_moe.routed_experts_fused(x_bf16, w_route, indices, w_gu_bf16, w_dn_bf16, executor=ex)
      )

    with jax.set_mesh(mesh):
      # The dense reference stays eager: it is cheap, and its bf16 rounding is the baseline the tolerance is set for.
      out_dense = m3_moe.routed_experts_fused(x_bf16, w_f32, indices, w_gu_bf16, w_dn_bf16, executor=m3_moe.DENSE)
      out_ep_unbounded = _jit_fused(ex_ep_unbounded)(w_f32)
      fused_ep = _jit_fused(ex_ep)
      out_ep = fused_ep(w_f32)
      out_ep_bf16 = fused_ep(w_f32.astype(jnp.bfloat16).astype(jnp.float32))
    np.testing.assert_array_equal(np.asarray(out_ep), np.asarray(out_ep_unbounded))
    np.testing.assert_allclose(np.asarray(out_ep), np.asarray(out_dense), rtol=1e-2, atol=5e-3)
    self.assertFalse(np.array_equal(np.asarray(out_ep), np.asarray(out_ep_bf16)))

  def test_compute_ep_overflow_stats_num_ep_groups_isolates_fsdp_replicas(self):
    # Two independent EP=4 groups across FSDP=2 (B=8): group 0 overloads EP rank 0 (experts 0,1)
    # while group 1 overloads EP rank 2 (experts 4,5).
    g0 = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, 8, 2))
    g1 = jnp.broadcast_to(jnp.array([[[4, 5]]], dtype=jnp.int32), (4, 8, 2))
    idx_fsdp2 = jnp.concatenate([g0, g1], axis=0)

    # Treating all B=8 as one EP group averages the two disjoint overloads down to 2.0x.
    merged = m3_moe.compute_ep_overflow_stats(idx_fsdp2, num_experts=8, ep_size=4, dropless_buffer_factor=2.0)
    self.assertFalse(merged["overflow_triggered"])
    self.assertAlmostEqual(merged["max_load_factor"], 2.0)

    # Passing num_ep_groups=2 isolates each EP group load (4.0x skew -> 1 overflow round at dbf=2.0).
    split = m3_moe.compute_ep_overflow_stats(
        idx_fsdp2, num_experts=8, ep_size=4, dropless_buffer_factor=2.0, num_ep_groups=2
    )
    self.assertEqual(split["num_slots_per_rank"], 16)
    self.assertEqual(split["dst_counts"].shape, (2, 4))
    self.assertTrue(split["overflow_triggered"])
    self.assertEqual(split["overflow_rounds"], 1)
    self.assertAlmostEqual(split["max_load_factor"], 4.0)

    with self.assertRaisesRegex(ValueError, "num_ep_groups"):
      m3_moe.compute_ep_overflow_stats(idx_fsdp2, num_experts=8, ep_size=4, num_ep_groups=0)
    with self.assertRaisesRegex(ValueError, "divisible by num_ep_groups"):
      m3_moe.compute_ep_overflow_stats(idx_fsdp2, num_experts=8, ep_size=4, num_ep_groups=3)

  def test_odd_bfloat16_dropless_buffer_aligns_to_32bit_for_sparsecore_ragged_sort(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    # Per-rank num_slots = 1 * 5 * 1 = 5; ceil(5 * 1.3) = 7 (odd in bf16), which aligns up to 8 rows.
    mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(
        batch=4, length=5, embed=1024, num_experts=8, top_k=1, dtype=jnp.bfloat16
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=1024, mlp=16, dtype=jnp.bfloat16)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)

    seen_sort_rows: list[int] = []

    def fake_sort(arr, perm, valid_end):
      del valid_end
      seen_sort_rows.append(int(arr.shape[0]))
      return arr[perm]

    def fake_unsort(arr, inv_perm, valid_end):
      del valid_end
      return arr[inv_perm]

    def fake_gmm_f(
        *,
        lhs,
        rhs,
        group_sizes,
        rhs_scale,
        preferred_element_type,
        maybe_quantize_lhs,
        tile_info=None,
        transpose_rhs=False,
    ):
      del rhs_scale, tile_info, maybe_quantize_lhs
      rhs_eff = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return jax.lax.ragged_dot(lhs, rhs_eff, group_sizes, preferred_element_type=jnp.float32).astype(
          preferred_element_type
      )

    def fake_tgmm_f(
        *,
        lhs,
        rhs,
        group_sizes,
        num_actual_groups=None,
        rhs_scale=None,
        precision=None,
        preferred_element_type,
        tile_info=None,
    ):
      del num_actual_groups, rhs_scale, precision, tile_info
      g = group_sizes.shape[0]
      ends = jnp.cumsum(group_sizes)
      gid = jnp.searchsorted(ends, jnp.arange(lhs.shape[0], dtype=jnp.int32), side="right")
      valid = jnp.arange(lhs.shape[0], dtype=jnp.int32) < ends[-1]
      one_hot = jax.nn.one_hot(jnp.minimum(gid, g - 1), g, dtype=jnp.float32) * valid[:, None]
      return jnp.einsum("mg,mk,mn->gkn", one_hot, lhs.astype(jnp.float32), rhs.astype(jnp.float32)).astype(
          preferred_element_type
      )

    def fake_ra2a_f(operand, output, in_off, send_sz, out_off, recv_sz, *, axis_name):
      return _cpu_ragged_all_to_all_ref(operand, output, in_off, send_sz, out_off, recv_sz, axis_name=axis_name)

    sc_7x = SimpleNamespace(num_cores=2, num_subcores=16, num_lanes=16)
    ex = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch="expert",
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=1.3,
        use_ragged_sort=True,
    )
    ref_out = jax.jit(lambda *a: m3_moe.routed_experts_fused(*a, executor=m3_moe.DENSE))(x, weights, indices, w_gu, wo)
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(pltpu, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=SimpleNamespace(num_lanes=128, sparse_core=sc_7x)),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fake_gmm_f),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=fake_tgmm_f),
        mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=fake_ra2a_f),
        mock.patch.object(ragged_sort, "a2a_ragged_sort", side_effect=fake_sort),
        mock.patch.object(ragged_sort, "a2a_ragged_unsort", side_effect=fake_unsort),
        jax.set_mesh(mesh),
    ):
      # Traced once under the mocks; the fakes record the static receive-buffer row count at trace time.
      got_out = jax.jit(lambda *a: m3_moe.routed_experts_fused(*a, executor=ex))(x, weights, indices, w_gu, wo)

    stats_bf16 = m3_moe.compute_ep_overflow_stats(
        indices, num_experts=8, ep_size=4, dropless_buffer_factor=1.3, dtype=jnp.bfloat16
    )
    self.assertEqual(stats_bf16["recv_buf_len"], 8)
    self.assertNotEmpty(seen_sort_rows)
    self.assertTrue(all(r == 8 for r in seen_sort_rows), msg=f"Expected aligned row count 8, got {seen_sort_rows}")
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=2e-2, atol=2e-2)

  # The four overflow scenarios each compile their own EP programs, so they run as separate (parallelizable) cases.
  @parameterized.named_parameters(
      ("ep_tp", "ep_tp"),
      ("explicit_mesh", "explicit"),
      ("context", "context"),
      ("divergent_fsdp", "divergent_fsdp"),
  )
  def test_active_overflow_explicit_tp_context_and_divergent_fsdp(self, scenario):
    """Verifies active overflow (any_overflow=True) across Explicit, TP, context>1, and divergent FSDP."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    from jax.sharding import AxisType  # pylint: disable=import-outside-toplevel

    devs = jax.devices()[:4]
    x, weights, _, _ = _make_routing_inputs(batch=4, length=8, embed=16, num_experts=8, top_k=2)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=16, mlp=12)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    target = jax.random.normal(jax.random.PRNGKey(314), x.shape, dtype=jnp.float32)

    # 100% of slots target EP rank 0 experts {0, 1}, forcing active overflow rounds at dbf=1.25.
    skew_idx = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), (4, 8, 2))
    self.assertTrue(
        m3_moe.compute_ep_overflow_stats(skew_idx, num_experts=8, ep_size=2, dropless_buffer_factor=1.25)[
            "overflow_triggered"
        ]
    )

    def _run_sep(ex, idx_in):
      def _fn(x_in, w_in, w0, w1, w_out):
        y = m3_moe.routed_experts(x_in, w_in, idx_in, w0, w1, w_out, executor=ex)
        return jnp.sum((y - target) ** 2), y

      return jax.jit(jax.value_and_grad(_fn, argnums=(0, 1, 2, 3, 4), has_aux=True))(x, weights, wi_0, wi_1, wo)

    def _run_fused(ex, idx_in):
      def _fn(x_in, w_in, w_gu, w_out):
        y = m3_moe.routed_experts_fused(x_in, w_in, idx_in, w_gu, w_out, executor=ex)
        return jnp.sum((y - target) ** 2), y

      return jax.jit(jax.value_and_grad(_fn, argnums=(0, 1, 2, 3), has_aux=True))(x, weights, w_gu_4d, wo)

    def _assert_matches(got_out, got_grads, ref_out, ref_grads):
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for g_got, g_ref in zip(got_grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)

    ex_ep_tp = m3_moe.MoEExecutor(
        kind="tokamax",
        batch="expert",
        experts="expert",
        mlp="tensor",
        dropless_buffer_factor=1.25,
    )

    if scenario == "ep_tp":
      # 1. ep=2, tp=2 with 4D gate_up_proj (both fused and unfused).
      (_, ref_sep), grads_ref_sep = _run_sep(m3_moe.DENSE, skew_idx)
      (_, ref_fused), grads_ref_fused = _run_fused(m3_moe.DENSE, skew_idx)
      mesh_ep_tp = create_mesh(ici={"expert": 2, "tensor": 2}, devices=devs)
      with jax.set_mesh(mesh_ep_tp):
        (_, got_sep), grads_sep = _run_sep(ex_ep_tp, skew_idx)
        (_, got_fused), grads_fused = _run_fused(ex_ep_tp, skew_idx)
      _assert_matches(got_sep, grads_sep, ref_sep, grads_ref_sep)
      _assert_matches(got_fused, grads_fused, ref_fused, grads_ref_fused)

    elif scenario == "explicit":
      # 2. AxisType.Explicit mesh with active overflow.
      (_, ref_fused), grads_ref_fused = _run_fused(m3_moe.DENSE, skew_idx)
      exp_mesh = jax.sharding.Mesh(
          np.asarray(devs).reshape(2, 2),
          ("expert", "tensor"),
          axis_types=(AxisType.Explicit, AxisType.Explicit),
      )
      with jax.set_mesh(exp_mesh):
        x_e = jax.device_put(x, NamedSharding(exp_mesh, P("expert", None, None)))
        w_e = jax.device_put(weights, NamedSharding(exp_mesh, P("expert", None, None)))
        i_e = jax.device_put(skew_idx, NamedSharding(exp_mesh, P("expert", None, None)))
        gu_e = jax.device_put(w_gu_4d, NamedSharding(exp_mesh, P("expert", None, None, "tensor")))
        dn_e = jax.device_put(wo, NamedSharding(exp_mesh, P("expert", "tensor", None)))
        t_e = jax.device_put(target, NamedSharding(exp_mesh, P("expert", None, None)))

        def _exp_fn(x_in, w_in, gu_in, dn_in):
          y = m3_moe.routed_experts_fused(x_in, w_in, i_e, gu_in, dn_in, executor=ex_ep_tp)
          return jnp.sum((y - t_e) ** 2), y

        (_, got_exp), grads_exp = jax.jit(jax.value_and_grad(_exp_fn, argnums=(0, 1, 2, 3), has_aux=True))(
            x_e, w_e, gu_e, dn_e
        )
      _assert_matches(got_exp, grads_exp, ref_fused, grads_ref_fused)

    elif scenario == "context":
      # 3. context=2, ep=2 with active overflow.
      (_, ref_fused), grads_ref_fused = _run_fused(m3_moe.DENSE, skew_idx)
      mesh_cp_ep = create_mesh(ici={"context": 2, "expert": 2}, devices=devs)
      ex_cp_ep = m3_moe.MoEExecutor(
          kind="tokamax",
          batch="expert",
          experts="expert",
          length="context",
          dropless_buffer_factor=1.25,
      )
      with jax.set_mesh(mesh_cp_ep):
        (_, got_cp), grads_cp = _run_fused(ex_cp_ep, skew_idx)
      _assert_matches(got_cp, grads_cp, ref_fused, grads_ref_fused)

    else:
      # 4. Divergent fsdp=2, ep=2 skew (group 0 overflows, group 1 balanced).
      bal_g1 = jnp.broadcast_to(jnp.array([[[0, 4]]], dtype=jnp.int32), (2, 8, 2))
      div_idx = jnp.concatenate([skew_idx[:2], bal_g1], axis=0)
      (_, ref_div), grads_ref_div = _run_fused(m3_moe.DENSE, div_idx)
      mesh_fsdp_ep = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=devs)
      ex_fsdp_ep = m3_moe.MoEExecutor(
          kind="tokamax",
          batch=("fsdp", "expert"),
          experts="expert",
          dropless_buffer_factor=1.25,
      )
      with jax.set_mesh(mesh_fsdp_ep):
        (_, got_div), grads_div = _run_fused(ex_fsdp_ep, div_idx)
      _assert_matches(got_div, grads_div, ref_div, grads_ref_div)


class M3MoeScatterFreeVjpTest(absltest.TestCase):
  """Tests for scatter-free and argsort-free routing VJPs in m3 MoEExecutor."""

  def test_gather_repeat_permute_rows_fwd_and_bwd_parity(self):
    key = jax.random.PRNGKey(123)
    num_tokens, d_dim = 16, 32
    for dtype in (jnp.bfloat16, jnp.float32):
      for top_k in (1, 2, 8):
        key, k1, k2, k3 = jax.random.split(key, 4)
        x = jax.random.normal(k1, (num_tokens, d_dim), dtype=dtype)
        perm = jax.random.permutation(k2, num_tokens * top_k)
        inv_perm = jnp.argsort(perm)
        w = jax.random.normal(k3, (num_tokens * top_k, d_dim), dtype=dtype)

        def ref_fn(inp, perm=perm, w=w, top_k=top_k):
          slot_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), top_k)
          sorted_x = inp[slot_ids][perm]
          return jnp.sum((sorted_x * w).astype(jnp.float32))

        def opt_fn(inp, perm=perm, inv_perm=inv_perm, w=w, top_k=top_k):
          sorted_x = m3_moe._gather_repeat_permute_rows(inp, perm, inv_perm, top_k)  # pylint: disable=protected-access
          return jnp.sum((sorted_x * w).astype(jnp.float32))

        ref_val, ref_grad = jax.jit(jax.value_and_grad(ref_fn))(x)
        opt_val, opt_grad = jax.jit(jax.value_and_grad(opt_fn))(x)
        np.testing.assert_allclose(np.asarray(opt_val), np.asarray(ref_val), rtol=0, atol=0)
        rtol, atol = (1e-5, 1e-5) if dtype == jnp.float32 else (2e-2, 1e-1)
        np.testing.assert_allclose(
            np.asarray(opt_grad, dtype=np.float32),
            np.asarray(ref_grad, dtype=np.float32),
            rtol=rtol,
            atol=atol,
        )

  def test_routing_vjps_emit_no_scatter_or_argsort(self):
    num_tokens, top_k, d_dim = 16, 8, 32
    x = jax.random.normal(jax.random.PRNGKey(1), (num_tokens, d_dim), dtype=jnp.bfloat16)
    slots = jax.random.normal(jax.random.PRNGKey(2), (num_tokens * top_k, d_dim), dtype=jnp.bfloat16)
    perm = jax.random.permutation(jax.random.PRNGKey(3), num_tokens * top_k)
    inv_perm = jnp.argsort(perm)

    def _collect_prims(closed_or_jaxpr) -> set[str]:
      jpr = getattr(closed_or_jaxpr, "jaxpr", closed_or_jaxpr)
      names: set[str] = set()
      for eqn in jpr.eqns:
        names.add(eqn.primitive.name)
        for v in eqn.params.values():
          if hasattr(v, "eqns") or hasattr(v, "jaxpr"):
            names.update(_collect_prims(v))
      return names

    def gather_loss(inp, p, ip):
      gathered = m3_moe._gather_repeat_permute_rows(inp, p, ip, top_k)  # pylint: disable=protected-access
      return jnp.sum(gathered.astype(jnp.float32))

    def permute_loss(inp, p, ip):
      return jnp.sum(m3_moe._permute_rows(inp, p, ip).astype(jnp.float32))  # pylint: disable=protected-access

    for fn, arg in ((gather_loss, x), (permute_loss, slots)):
      prims = _collect_prims(jax.make_jaxpr(jax.grad(fn))(arg, perm, inv_perm))
      self.assertNotIn("scatter-add", prims)
      self.assertNotIn("sort", prims)

    # Negative controls: naive indexing emits "scatter-add", and _permute_rows without inv_perm emits "sort".
    def naive_gather_loss(inp, p):
      slot_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), top_k)
      return jnp.sum(inp[slot_ids][p].astype(jnp.float32))

    def permute_no_inv_loss(inp, p):
      return jnp.sum(m3_moe._permute_rows(inp, p).astype(jnp.float32))  # pylint: disable=protected-access

    self.assertIn("scatter-add", _collect_prims(jax.make_jaxpr(jax.grad(naive_gather_loss))(x, perm)))
    self.assertIn("sort", _collect_prims(jax.make_jaxpr(jax.grad(permute_no_inv_loss))(slots, perm)))


def _make_ungated_weights(
    num_experts: int = 8,
    embed: int = 16,
    mlp: int = 16,
    *,
    seed: int = 20,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds deterministic float32 `(up_proj, down_proj, post_expert_norm_weight)`."""
  k0, k1, k2 = jax.random.split(jax.random.key(seed), 3)
  up = jax.random.normal(k0, (num_experts, embed, mlp), dtype=jnp.float32) / math.sqrt(embed)
  down = jax.random.normal(k1, (num_experts, mlp, embed), dtype=jnp.float32) / math.sqrt(mlp)
  norm_w = 1.0 + 0.25 * jax.random.normal(k2, (num_experts, embed), dtype=jnp.float32)
  return up, down, norm_w


def _ungated_slot_reference(x, weights, indices, up, down, norm_w=None, eps=1e-6):
  """Per-slot gather reference mirroring non-gated `relu^2` experts + optional norm in float32."""
  hp = jax.lax.Precision.HIGHEST
  hidden = jnp.square(jax.nn.relu(jnp.einsum("bsd,bskdm->bskm", x, up[indices], precision=hp)))
  y = jnp.einsum("bskm,bskmd->bskd", hidden, down[indices], precision=hp)
  if norm_w is not None:
    y = y * jax.lax.rsqrt(jnp.mean(jnp.square(y), axis=-1, keepdims=True) + eps) * norm_w[indices]
  return jnp.sum(y * weights[..., None], axis=2)


def _sharded_ungated_executor(**kwargs) -> m3_moe.MoEExecutor:
  return m3_moe.MoEExecutor(kind="tokamax", batch="expert", experts="expert", mlp="tensor", **kwargs)


class UngatedExpertTest(parameterized.TestCase):
  """Non-gated `relu^2` experts across executors and `(EP, TP)`."""

  def _inputs(self, skew: bool = False):
    x, weights, indices, _ = _make_routing_inputs(batch=8, length=4, embed=16, num_experts=8, top_k=2)
    if skew:
      indices = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), indices.shape)
    up, down, _ = _make_ungated_weights()
    target = jax.random.normal(jax.random.key(5), x.shape, dtype=jnp.float32)
    return x, weights, indices, up, down, target

  def _value_and_grads(self, ex, x, weights, indices, up, down, target):
    """Computes scalar MSE loss and gradients for all ungated MoE inputs."""

    def _loss(x_in, w_in, up_in, dn_in):
      y = ex.ungated(x_in, w_in, indices, up_in, dn_in)
      return jnp.sum((y - target) ** 2), y

    return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(x, weights, up, down)

  @parameterized.named_parameters(
      ("dense", "dense"),
      ("ragged_dot", "ragged_dot"),
  )
  def test_single_device_matches_slot_reference_forward_and_grad(self, kind):
    x, weights, indices, up, down, target = self._inputs()

    def _ref_loss(x_in, w_in, up_in, dn_in):
      y = _ungated_slot_reference(x_in, w_in, indices, up_in, dn_in)
      return jnp.sum((y - target) ** 2), y

    (_, ref_y), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        x, weights, up, down
    )
    (_, got_y), got_grads = self._value_and_grads(m3_moe.MoEExecutor(kind), x, weights, indices, up, down, target)
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-5)

  def test_single_device_capacity_factor_forward_and_grad(self):
    x, weights, indices, up, down, target = self._inputs(skew=True)
    (_, dropless_y), _ = self._value_and_grads(m3_moe.DENSE, x, weights, indices, up, down, target)
    (_, ref_y), ref_grads = self._value_and_grads(
        m3_moe.MoEExecutor("dense", capacity_factor=0.75), x, weights, indices, up, down, target
    )
    (_, got_y), got_grads = self._value_and_grads(
        m3_moe.MoEExecutor("ragged_dot", capacity_factor=0.75), x, weights, indices, up, down, target
    )
    self.assertGreater(float(jnp.max(jnp.abs(got_y - dropless_y))), 1e-2)
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-5)

  @parameterized.named_parameters(
      ("ep1_tp2", 1, 2, 0.0),
      ("ep2_tp2", 2, 2, 0.0),
      ("ep2_tp2_overflow", 2, 2, 1.25),
  )
  def test_sharded_forward_all_leaf_grad_parity_and_zero_weight_all_gather(self, ep, tp, dbf):
    if jax.device_count() < ep * tp:
      self.skipTest(f"Requires >= {ep * tp} JAX devices.")
    overflow = dbf > 0
    x, weights, indices, up, down, target = self._inputs(skew=overflow)
    if overflow:
      stats = m3_moe.compute_ep_overflow_stats(indices, num_experts=8, ep_size=ep, dropless_buffer_factor=dbf)
      self.assertTrue(stats["overflow_triggered"])
      self.assertEqual(stats["tokens_dropped"], 0)
    (_, ref_y), ref_grads = self._value_and_grads(m3_moe.DENSE, x, weights, indices, up, down, target)

    mesh = create_mesh(ici={"fsdp": 1, "expert": ep, "tensor": tp}, devices=jax.devices()[: ep * tp])
    ex = _sharded_ungated_executor(dropless_buffer_factor=dbf)
    with jax.set_mesh(mesh):
      (_, got_y), got_grads = self._value_and_grads(ex, x, weights, indices, up, down, target)
      up_d = jax.device_put(up, NamedSharding(mesh, P("expert", None, "tensor")))
      down_d = jax.device_put(down, NamedSharding(mesh, P("expert", "tensor", None)))

      def _loss(up_in, dn_in):
        return jnp.sum((ex.ungated(x, weights, indices, up_in, dn_in) - target) ** 2)

      hlo = jax.jit(jax.grad(_loss, argnums=(0, 1))).lower(up_d, down_d).compile().as_text()
      if tp > 1:
        hlo_pos = (
            jax.jit(lambda v: jax.lax.with_sharding_constraint(v, NamedSharding(mesh, P(None, None, None))))
            .lower(up_d)
            .compile()
            .as_text()
        )
        self.assertRegex(hlo_pos, _ALL_GATHER_OP_RE)

    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)
    float_ag = [ln for ln in hlo.splitlines() if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[[0-9,]+\]", ln)]
    self.assertEmpty(float_ag, msg=f"Expected zero float weight all-gather on EP={ep}, TP={tp}; got {float_ag}")


class UngatedExpertNormTest(parameterized.TestCase):
  """Pre-combine per-expert RMSNorm and `_tokamax_ragged_dot` tangent-dtype VJP."""

  _EPS = 1e-6

  def _inputs(self, skew: bool = False):
    x, weights, indices, _ = _make_routing_inputs(batch=8, length=4, embed=16, num_experts=8, top_k=2)
    if skew:
      indices = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), indices.shape)
    up, down, norm_w = _make_ungated_weights()
    target = jax.random.normal(jax.random.key(5), x.shape, dtype=jnp.float32)
    return x, weights, indices, up, down, norm_w, target

  def _value_and_grads(self, ex, x, weights, indices, up, down, norm_w, target):
    def _loss(x_in, w_in, up_in, dn_in, nw_in):
      y = ex.ungated(x_in, w_in, indices, up_in, dn_in, post_expert_norm_weight=nw_in, post_expert_norm_eps=self._EPS)
      return jnp.sum((y - target) ** 2), y

    return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(x, weights, up, down, norm_w)

  @parameterized.named_parameters(("dense", m3_moe.DENSE), ("ragged_dot", m3_moe.RAGGED_DOT))
  def test_single_device_with_norm_matches_slot_reference_forward_and_grad(self, executor):
    x, weights, indices, up, down, norm_w, target = self._inputs()

    def _ref_loss(x_in, w_in, up_in, dn_in, nw_in):
      y = _ungated_slot_reference(x_in, w_in, indices, up_in, dn_in, nw_in, self._EPS)
      return jnp.sum((y - target) ** 2), y

    (_, ref_y), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        x, weights, up, down, norm_w
    )
    (_, got_y), got_grads = self._value_and_grads(executor, x, weights, indices, up, down, norm_w, target)
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-5)

  @parameterized.named_parameters(
      ("ep1_tp2_with_norm", 1, 2, 0.0),
      ("ep2_tp2_with_norm_no_overflow", 2, 2, 0.0),
      ("ep2_tp2_with_norm_overflow", 2, 2, 1.25),
  )
  def test_sharded_with_norm_parity_and_zero_weight_all_gather(self, ep, tp, dbf):
    if jax.device_count() < ep * tp:
      self.skipTest(f"Requires >= {ep * tp} JAX devices.")
    x, weights, indices, up, down, norm_w, target = self._inputs(skew=dbf > 0)
    (_, ref_y), ref_grads = self._value_and_grads(m3_moe.DENSE, x, weights, indices, up, down, norm_w, target)
    mesh = create_mesh(ici={"fsdp": 1, "expert": ep, "tensor": tp}, devices=jax.devices()[: ep * tp])
    ex = _sharded_ungated_executor(dropless_buffer_factor=dbf)
    with jax.set_mesh(mesh):
      (_, got_y), got_grads = self._value_and_grads(ex, x, weights, indices, up, down, norm_w, target)
      up_d = jax.device_put(up, NamedSharding(mesh, P("expert", None, "tensor")))
      dn_d = jax.device_put(down, NamedSharding(mesh, P("expert", "tensor", None)))
      nw_d = jax.device_put(norm_w, NamedSharding(mesh, P("expert", None)))

      def _loss(u, d, nw):
        y = ex.ungated(x, weights, indices, u, d, post_expert_norm_weight=nw, post_expert_norm_eps=self._EPS)
        return jnp.sum((y - target) ** 2)

      hlo = jax.jit(jax.grad(_loss, argnums=(0, 1, 2))).lower(up_d, dn_d, nw_d).compile().as_text()
      if tp > 1:
        hlo_pos = (
            jax.jit(lambda v: jax.lax.with_sharding_constraint(v, NamedSharding(mesh, P(None, None, None))))
            .lower(up_d)
            .compile()
            .as_text()
        )
        self.assertRegex(hlo_pos, _ALL_GATHER_OP_RE)

    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-4, atol=1e-4)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-4, atol=1e-4)
    float_ag = [ln for ln in hlo.splitlines() if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[[0-9,]+\]", ln)]
    self.assertEmpty(float_ag, msg=f"Expected zero float weight all-gather on EP={ep}, TP={tp}; got {float_ag}")

  def test_negative_controls_norm_weight_and_tp_psum_order(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    x, weights, indices, up, down, norm_w, _ = self._inputs()
    ref = m3_moe.DENSE.ungated(
        x, weights, indices, up, down, post_expert_norm_weight=norm_w, post_expert_norm_eps=self._EPS
    )
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    ex = _sharded_ungated_executor()
    orig_norm = m3_moe._apply_local_post_expert_norm  # pylint: disable=protected-access

    def _norm_then_psum(expert_out, group_sizes, norm_weight, *, eps, tp_axes, out_dtype):
      normed = orig_norm(expert_out, group_sizes, norm_weight, eps=eps, tp_axes=(), out_dtype=out_dtype)
      return jax.lax.psum(normed, tp_axes) if tp_axes else normed

    def _run(nw):
      return jax.jit(
          lambda: ex.ungated(x, weights, indices, up, down, post_expert_norm_weight=nw, post_expert_norm_eps=self._EPS)
      )()

    with jax.set_mesh(mesh):
      got = _run(norm_w)
      perturbed = _run(norm_w.at[0].multiply(1.5))
      with mock.patch.object(m3_moe, "_apply_local_post_expert_norm", _norm_then_psum):
        psum_after_norm = _run(norm_w)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-4, atol=1e-4)
    self.assertGreater(float(jnp.max(jnp.abs(perturbed - ref))), 1e-2)
    self.assertGreater(float(jnp.max(jnp.abs(psum_after_norm - ref))), 1e-1)

  def test_invalid_post_expert_norm_weight_shape_and_eps_raise(self):
    x, weights, indices, up, down, norm_w, _ = self._inputs()
    with self.assertRaisesRegex(ValueError, "post_expert_norm_weight must have shape"):
      m3_moe.DENSE.ungated(x, weights, indices, up, down, post_expert_norm_weight=norm_w[:, :1])
    for bad_eps in (0.0, -1e-6, float("nan"), float("inf")):
      with self.subTest(eps=bad_eps), self.assertRaisesRegex(ValueError, "post_expert_norm_eps must be > 0"):
        m3_moe.DENSE.ungated(x, weights, indices, up, down, post_expert_norm_weight=norm_w, post_expert_norm_eps=bad_eps)

  def test_tokamax_bf16_norm_overflow_grad_preserves_operand_tangent_dtypes(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 JAX devices.")
    x, weights, indices, up, down, norm_w, target = self._inputs(skew=True)
    x_bf, w_bf = x.astype(jnp.bfloat16), weights.astype(jnp.bfloat16)
    up_bf, dn_bf = up.astype(jnp.bfloat16), down.astype(jnp.bfloat16)
    (_, ref_y), ref_grads = self._value_and_grads(m3_moe.DENSE, x_bf, w_bf, indices, up_bf, dn_bf, norm_w, target)
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    ex = _sharded_ungated_executor(dropless_buffer_factor=1.25)
    with jax.set_mesh(mesh):
      (_, got_y), got_grads = self._value_and_grads(ex, x_bf, w_bf, indices, up_bf, dn_bf, norm_w, target)
    self.assertEqual(got_y.dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(got_y, dtype=np.float32), np.asarray(ref_y, dtype=np.float32), rtol=2e-2, atol=2e-2
    )
    for g_got, g_ref in zip(got_grads, ref_grads):
      self.assertEqual(g_got.dtype, g_ref.dtype)
      np.testing.assert_allclose(
          np.asarray(g_got, dtype=np.float32), np.asarray(g_ref, dtype=np.float32), rtol=2e-2, atol=2e-2
      )

    @functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
    def _leaky_vjp(lhs, rhs, gs, out_dtype, precision):
      del precision
      return jax.lax.ragged_dot(lhs, rhs, gs, preferred_element_type=jnp.float32).astype(out_dtype)

    def _leaky_fwd(lhs, rhs, gs, out_dtype, precision):
      return _leaky_vjp(lhs, rhs, gs, out_dtype, precision), (lhs, rhs, gs)

    def _leaky_bwd(out_dtype, precision, res, grad):
      del precision
      lhs, rhs, gs = res
      _, vjp_fn = jax.vjp(
          lambda l, r: jax.lax.ragged_dot(l, r, gs, preferred_element_type=jnp.float32).astype(out_dtype), lhs, rhs
      )
      dlhs, drhs = vjp_fn(grad)
      return dlhs, drhs.astype(out_dtype), None

    _leaky_vjp.defvjp(_leaky_fwd, _leaky_bwd)

    def _leaky_tokamax_call(lhs_pad, rhs_pad, group_sizes, out_dtype, precision, implementation="mosaic"):
      del implementation
      return _leaky_vjp(
          lhs_pad, rhs_pad, jnp.asarray(getattr(group_sizes, "value", group_sizes), dtype=jnp.int32), out_dtype, precision
      )

    lhs_m, rhs_m = jnp.ones((8, 16), dtype=jnp.bfloat16), jnp.ones((2, 16, 16), dtype=jnp.bfloat16)
    gs_m = jnp.array([4, 4], dtype=jnp.int32)

    def _cond_mm(fn, l_in, r_in):
      return jax.lax.cond(
          jnp.bool_(True),
          lambda op: fn(op[0], op[1]),
          lambda op: jnp.zeros((op[0].shape[0], op[1].shape[2]), dtype=jnp.float32),
          (l_in, r_in),
      )

    with self.assertRaises((AssertionError, ValueError)):
      jax.jit(
          jax.grad(
              lambda l_in, r_in: jnp.sum(
                  _cond_mm(
                      lambda a, b: _leaky_tokamax_call(a, b, gs_m, jnp.float32, jax.lax.Precision.DEFAULT), l_in, r_in
                  )
              ),
              argnums=(0, 1),
          )
      )(lhs_m, rhs_m)

    @functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
    def _fixed_cond(l_in, r_in):
      return _cond_mm(
          lambda a, b: m3_moe.grouped_matmul(
              a, b, gs_m, backend="tokamax", is_tpu=True, preferred_element_type=jnp.float32, cast_tangent_dtypes=True
          ),
          l_in,
          r_in,
      )

    with mock.patch.object(m3_kernels, "_tokamax_ragged_dot_call", side_effect=_leaky_tokamax_call):
      dl, dr = jax.jit(jax.grad(lambda l_in, r_in: jnp.sum(_fixed_cond(l_in, r_in)), argnums=(0, 1)))(lhs_m, rhs_m)
      dl_def, dr_def = jax.jit(
          jax.grad(
              lambda l_in, r_in: jnp.sum(
                  m3_moe.grouped_matmul(
                      l_in, r_in, gs_m, backend="tokamax", is_tpu=True, preferred_element_type=jnp.float32
                  )
              ),
              argnums=(0, 1),
          )
      )(lhs_m, rhs_m)
      mesh_ep1 = create_mesh(ici={"fsdp": 1, "expert": 1, "tensor": 2}, devices=jax.devices()[:2])
      ex_ep1 = _sharded_ungated_executor()
      tokamax_vjp = m3_kernels._tokamax_ragged_dot  # pylint: disable=protected-access
      with (
          mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
          mock.patch.object(m3_kernels, "_tokamax_ragged_dot", wraps=tokamax_vjp) as vjp_spy,
          jax.set_mesh(mesh_ep1),
      ):
        _, g_ep1 = self._value_and_grads(ex_ep1, x_bf, w_bf, indices, up_bf, dn_bf, norm_w, target)
        self.assertEqual(vjp_spy.call_count, 1)
        dr_ep1_no_norm = jax.jit(jax.grad(lambda d: jnp.sum(ex_ep1.ungated(x_bf, w_bf, indices, up_bf, d))))(dn_bf)
        self.assertEqual(vjp_spy.call_count, 1)

    self.assertEqual(
        (dl.dtype, dr.dtype, dl_def.dtype, dr_def.dtype, g_ep1[2].dtype, g_ep1[3].dtype, dr_ep1_no_norm.dtype),
        (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.float32),
    )


def _situ_glu(g: jax.Array, u: jax.Array, g_cap: float = 4.0, u_cap: float = 25.0) -> jax.Array:
  """Softcapped SwiGLU: `soft_cap(gate, 4.0) * sigmoid(gate) * soft_cap(up, 25.0)` in f32."""
  g32, u32 = g.astype(jnp.float32), u.astype(jnp.float32)
  return (jnp.tanh(g32 / g_cap) * g_cap) * jax.nn.sigmoid(g32) * (jnp.tanh(u32 / u_cap) * u_cap)


class GatedActivationSiTUGLUTest(parameterized.TestCase):
  """Tests binary `gated_activation` (SiTU-GLU) parity, HLO sharding, `drhs` f32, and errors."""

  @staticmethod
  def _inputs(*, batch: int, length: int, num_experts: int, dtype, seed: int = 0, saturate: bool = True):
    """Builds routing inputs, full-expert probs, and weights with an empty expert and `-1` slot."""
    x, _, indices, probs = _make_routing_inputs(
        batch=batch, length=length, embed=16, num_experts=num_experts - 1, top_k=2, dtype=dtype, seed=seed
    )
    probs_full = jnp.pad(probs, ((0, 0), (0, 0), (0, 1))).astype(dtype)
    weights, indices = m3_moe.apply_forced_routed_experts(probs_full, indices.at[0, 0, 1].set(-1), norm_topk_prob=True)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=16, mlp=16, dtype=jnp.float32, seed=seed + 10)
    if saturate:
      wi_0, wi_1 = wi_0 * 4.5, wi_1 * 20.0
    return x, weights, indices, probs_full, wi_0.astype(dtype), wi_1.astype(dtype), wo.astype(dtype)

  @staticmethod
  def _assert_close(got_tree, ref_tree, tol: float) -> None:
    """Asserts all leaves of `got_tree` match `ref_tree` in float32 within `tol`."""
    for got, ref in zip(jax.tree_util.tree_leaves(got_tree), jax.tree_util.tree_leaves(ref_tree)):
      np.testing.assert_allclose(np.asarray(got, dtype=np.float32), np.asarray(ref, dtype=np.float32), rtol=tol, atol=tol)

  @parameterized.named_parameters(("f32", jnp.float32, 1e-4), ("bf16", jnp.bfloat16, 2e-2))
  def test_situ_glu_single_device_all_paths_forward_and_grad_parity(self, dtype, tol):
    x, weights, indices, probs, wi_0, wi_1, wo = self._inputs(
        batch=3, length=5, num_experts=5, dtype=dtype, saturate=(dtype == jnp.float32)
    )
    w_gu3, w_gu4 = jnp.concatenate([wi_0, wi_1], axis=-1), jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(97), x.shape, dtype=jnp.float32)
    kw = {"gated_activation": _situ_glu}
    fkw = {"forced_routed_experts": indices, "norm_topk_prob": True, **kw}
    ex_rag, ex_tok = m3_moe.RAGGED_DOT, m3_moe.MoEExecutor("tokamax")

    def _vg(fn, *args):
      def _loss(*p):
        y = fn(*p)
        return jnp.sum(y.astype(jnp.float32) * cot), y

      return jax.value_and_grad(_loss, tuple(range(len(args))), has_aux=True)(*args)

    def _unmeshed(ex):
      def _call(xi, gu, dn):
        return m3_moe.grouped_unsharded_fused(xi, weights, indices, gu, dn, executor=ex, is_tpu=False, **kw)

      return jax.jit(lambda a, b, c: _vg(_call, a, b, c))(x, w_gu4, wo)

    unmeshed = [_unmeshed(ex_rag), _unmeshed(ex_tok)]
    with jax.set_mesh(create_mesh(devices=jax.devices()[:1])):

      @jax.jit
      def _run(xi, w0, w1, dn, gu3, gu4):
        (_, ref_out), ref_g = _vg(lambda a, b, c, d: m3_moe.DENSE(a, weights, indices, b, c, d, **kw), xi, w0, w1, dn)
        outs = [
            m3_moe.DENSE.fused(xi, weights, indices, gu3, dn, **kw),
            m3_moe.DENSE.fused(xi, weights, indices, gu4, dn, **kw),
        ]
        g_sep, g_f3, g_f4 = [], [], []
        for ex in (ex_rag, ex_tok):
          outs.append(ex(xi, probs, None, w0, w1, dn, **fkw))
          g_sep.append(_vg(lambda a, b, c, d, e=ex: e(a, weights, indices, b, c, d, **kw), xi, w0, w1, dn))
          g_f3.append(_vg(lambda a, g, d, e=ex: e.fused(a, weights, indices, g, d, **kw), xi, gu3, dn))
          g_f4.append(_vg(lambda a, g, d, e=ex: e.fused(a, weights, indices, g, d, **kw), xi, gu4, dn))
          g_f4.append(_vg(lambda a, g, d, e=ex: e.fused(a, probs, None, g, d, **fkw), xi, gu4, dn))
        return ref_out, ref_g, outs, g_sep, g_f3, g_f4

      ref_out, ref_g, outs, g_sep, g_f3, g_f4 = _run(x, wi_0, wi_1, wo, w_gu3, w_gu4)

    table = m3_moe.combine_weights(weights.astype(jnp.float32), indices, 5)
    prec = jax.lax.Precision.HIGHEST
    g_ref = jnp.einsum("bse,neh->bsnh", x.astype(jnp.float32), wi_0.astype(jnp.float32), precision=prec)
    u_ref = jnp.einsum("bse,neh->bsnh", x.astype(jnp.float32), wi_1.astype(jnp.float32), precision=prec)
    direct_ref = jnp.einsum(
        "bsnh,nhe->bse", _situ_glu(g_ref, u_ref) * table[..., None], wo.astype(jnp.float32), precision=prec
    )
    for got in [ref_out, *outs]:
      self._assert_close(got, direct_ref, tol)
    ref_gu3, ref_gu4 = jnp.concatenate([ref_g[1], ref_g[2]], axis=-1), jnp.stack([ref_g[1], ref_g[2]], axis=2)
    for (_, y), g in g_sep:
      self._assert_close((y, g), (ref_out, ref_g), tol)
    for (_, y), g in g_f3:
      self._assert_close((y, g), (ref_out, (ref_g[0], ref_gu3, ref_g[3])), tol)
    for (_, y), g in [*g_f4, *unmeshed]:
      self._assert_close((y, g), (ref_out, (ref_g[0], ref_gu4, ref_g[3])), tol)
    if dtype == jnp.bfloat16:
      g_bf = jax.random.normal(jax.random.key(11), (4, 8), dtype=jnp.bfloat16) * 4.5
      u_bf = jax.random.normal(jax.random.key(12), (4, 8), dtype=jnp.bfloat16) * 20.0
      apply_gated = m3_moe._apply_gated_activation  # pylint: disable=protected-access
      got_act = apply_gated(g_bf, u_bf, activation=jax.nn.silu, swiglu_limit=None, out_dtype=jnp.bfloat16, **kw)
      self.assertEqual(got_act.dtype, jnp.bfloat16)
      self._assert_close(got_act, _situ_glu(g_bf, u_bf).astype(jnp.bfloat16), 0.0)

  def test_situ_glu_sharded_ep_tp_parity_hlo_and_drhs_f32(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    x, weights, indices, probs, wi_0, wi_1, wo = self._inputs(batch=8, length=4, num_experts=8, dtype=jnp.float32, seed=2)
    w_gu4 = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(98), x.shape, dtype=jnp.float32)

    def _ref_loss(xi, wi, idxi, gui, dni):
      y = m3_moe.DENSE.fused(xi, wi, idxi, gui, dni, gated_activation=_situ_glu)
      return jnp.sum(y * cot), y

    ref_fn = jax.jit(jax.value_and_grad(_ref_loss, (0, 3, 4), has_aux=True))
    sharding = DefaultSharding()
    for ep, tp, dbf in ((1, 2, 0.0), (2, 2, 1.25)):
      if ep == 2:
        skew_idx = jnp.broadcast_to(jnp.array([[[0, 1]]], dtype=jnp.int32), indices.shape).at[0, 0, 1].set(-1)
        w_cur, idx_cur = m3_moe.apply_forced_routed_experts(probs, skew_idx, norm_topk_prob=True)
        stats = m3_moe.compute_ep_overflow_stats(idx_cur, num_experts=8, ep_size=ep, dropless_buffer_factor=dbf)
        self.assertTrue(stats["overflow_triggered"])
        self.assertEqual(stats["tokens_dropped"], 0)
      else:
        w_cur, idx_cur = weights, indices
      (_, ref_y), ref_grads = ref_fn(x, w_cur, idx_cur, w_gu4, wo)
      mesh = create_mesh(ici={"fsdp": 1, "expert": ep, "tensor": tp}, devices=jax.devices()[: ep * tp])
      ex = m3_moe.MoEExecutor("tokamax", ("data", "fsdp", "expert"), "expert", "tensor", dropless_buffer_factor=dbf)
      with jax.set_mesh(mesh):
        tok_s = NamedSharding(mesh, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
        rk_s = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
        gu4_s = NamedSharding(mesh, sharding("gate_up_4d", ("experts", "expert_embed", None, "expert_mlp")))
        dn_s = NamedSharding(mesh, sharding("wo", ("experts", "expert_mlp", "expert_embed")))
        x_d, w_d, idx_d, p_d = jax.device_put((x, w_cur, idx_cur, probs), (tok_s, rk_s, rk_s, rk_s))
        gu4_d, dn_d, cot_d = jax.device_put((w_gu4, wo, cot), (gu4_s, dn_s, tok_s))

        def _dist_loss(xi, gui, dni, e=ex, wd=w_d, idd=idx_d, cd=cot_d):
          y = e.fused(xi, wd, idd, gui, dni, gated_activation=_situ_glu)
          return jnp.sum(y * cd), y

        compiled = jax.jit(jax.value_and_grad(_dist_loss, (0, 1, 2), has_aux=True)).lower(x_d, gu4_d, dn_d).compile()
        (_, got_y), got_grads = compiled(x_d, gu4_d, dn_d)
        if ep == 2:
          got_forced = jax.jit(
              lambda xi, gui, dni, e=ex, pd=p_d, idd=idx_d: e.fused(
                  xi, pd, None, gui, dni, forced_routed_experts=idd, norm_topk_prob=True, gated_activation=_situ_glu
              )
          )(x_d, gu4_d, dn_d)
          self._assert_close(got_forced, ref_y, 1e-4)
        hlo_pos = (
            jax.jit(
                lambda v, m=mesh: jax.lax.with_sharding_constraint(v, NamedSharding(m, P("expert", None, None, None)))
            )
            .lower(gu4_d)
            .compile()
            .as_text()
        )
        self.assertRegex(hlo_pos, _ALL_GATHER_OP_RE)
      self._assert_close((got_y, got_grads), (ref_y, ref_grads), 1e-4)
      float_ag = [
          ln
          for ln in compiled.as_text().splitlines()
          if _ALL_GATHER_OP_RE.search(ln) and re.search(r"f32\[[0-9,]+\]", ln)
      ]
      self.assertEmpty(float_ag, msg=f"Unexpected float all-gather on EP={ep}, TP={tp}: {float_ag}")

    @functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
    def _mock_tok(lhs, rhs, gs, out_dtype, precision):
      del precision
      return jax.lax.ragged_dot(lhs, rhs, gs, preferred_element_type=jnp.float32).astype(out_dtype)

    def _mock_tok_bwd(out_dtype, precision, res, grad):
      del precision
      dlhs, drhs = jax.vjp(
          lambda l, r: jax.lax.ragged_dot(l, r, res[2], preferred_element_type=jnp.float32).astype(out_dtype),
          res[0],
          res[1],
      )[1](grad)
      return dlhs, drhs.astype(out_dtype), None

    _mock_tok.defvjp(lambda l, r, g, dt, p: (_mock_tok(l, r, g, dt, p), (l, r, g)), _mock_tok_bwd)
    mesh_ep1 = create_mesh(ici={"fsdp": 1, "expert": 1, "tensor": 2}, devices=jax.devices()[:2])
    ex_ep1 = m3_moe.MoEExecutor("tokamax", ("data", "fsdp", "expert"), "expert", "tensor")
    x_bf, w_bf, idx_bf, _, w0_bf, w1_bf, dn_bf = self._inputs(
        batch=8, length=4, num_experts=8, dtype=jnp.bfloat16, seed=3, saturate=False
    )
    gu4_bf = jnp.stack([w0_bf, w1_bf], axis=2)
    tok_mod = m3_kernels if hasattr(m3_kernels, "_tokamax_ragged_dot") else m3_moe
    tok_vjp = tok_mod._tokamax_ragged_dot  # pylint: disable=protected-access

    def _fake_call(l, r, gs, dt, p, implementation="mosaic"):
      del implementation
      return _mock_tok(l, r, jnp.asarray(getattr(gs, "value", gs), dtype=jnp.int32), dt, p)

    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(tok_mod, "_tokamax_ragged_dot_call", side_effect=_fake_call),
        mock.patch.object(tok_mod, "_tokamax_ragged_dot", wraps=tok_vjp) as vjp_spy,
        jax.set_mesh(mesh_ep1),
    ):

      def _bf_loss(xi, gui, dni):
        return jnp.sum(ex_ep1.fused(xi, w_bf, idx_bf, gui, dni, gated_activation=_situ_glu).astype(jnp.float32))

      gx, ggu, gdn = jax.jit(jax.grad(_bf_loss, (0, 1, 2)))(x_bf, gu4_bf, dn_bf)
      self.assertEqual(vjp_spy.call_count, 0)
    self.assertEqual((gx.dtype, ggu.dtype, gdn.dtype), (jnp.bfloat16, jnp.bfloat16, jnp.float32))

  def test_situ_glu_validation_and_negative_controls(self):
    x, weights, indices, _, wi_0, wi_1, wo = self._inputs(batch=2, length=4, num_experts=5, dtype=jnp.float32, seed=4)
    w_gu4, o = jnp.stack([wi_0, wi_1], axis=2), jnp.ones((2, 4))
    apply_gated = m3_moe._apply_gated_activation  # pylint: disable=protected-access
    for fn in (
        lambda: m3_moe.DENSE(x, weights, indices, wi_0, wi_1, wo, swiglu_limit=1.0, gated_activation=_situ_glu),
        lambda: m3_moe.DENSE.fused(x, weights, indices, w_gu4, wo, swiglu_limit=1.0, gated_activation=_situ_glu),
        lambda: m3_moe.grouped_unsharded_fused(
            x, weights, indices, w_gu4, wo, swiglu_limit=1.0, gated_activation=_situ_glu
        ),
        lambda: apply_gated(
            o, o, activation=jax.nn.silu, swiglu_limit=1.0, out_dtype=jnp.float32, gated_activation=_situ_glu
        ),
    ):
      with self.assertRaisesRegex(ValueError, "cannot both be set"):
        fn()
    ex = m3_moe.MoEExecutor("tokamax")
    bad_acts = (
        lambda g, u: (jnp.tanh(g / 4.0) * 4.0) * jax.nn.sigmoid(jnp.tanh(g / 4.0) * 4.0) * (jnp.tanh(u / 25.0) * 25.0),
        lambda g, u: (jnp.tanh(g / 4.0) * 4.0) * jax.nn.sigmoid(g) * u,
    )
    with jax.set_mesh(create_mesh(devices=jax.devices()[:1])):
      ref_out = jax.jit(lambda: ex.fused(x, weights, indices, w_gu4, wo, gated_activation=_situ_glu))()
      for bad_act in bad_acts:
        bad_out = jax.jit(lambda act=bad_act: ex.fused(x, weights, indices, w_gu4, wo, gated_activation=act))()
        self.assertGreater(float(jnp.max(jnp.abs(bad_out - ref_out))), 1e-2)


class MoEBF16OptsTest(parameterized.TestCase):
  """Tests `_chunk_indices_from_ends`, `_backward_wgrad_tie`, `_gather_token_slots`, and validation."""

  def test_chunk_indices_and_wgrad_tie_helpers(self):
    """Verifies O(N) prefix-sum chunk indices match searchsorted and wgrad tie preserves exact grads."""
    ends = jnp.array([0, 3, 3, 7, 12], dtype=jnp.int32)
    row_idx = jnp.arange(15, dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(m3_moe._chunk_indices_from_ends(ends, 15)),  # pylint: disable=protected-access
        np.asarray(jnp.searchsorted(ends, row_idx, side="right")),
    )
    x = jnp.array([[1.0, -2.0], [3.0, 0.5]], dtype=jnp.float32)
    w = (jnp.array([[0.5, 1.5], [-1.0, 2.0]], dtype=jnp.float32),)
    v_tie, (dx_tie, dw_tie) = jax.value_and_grad(
        lambda xi, wi: jnp.sum(
            m3_moe._backward_wgrad_tie(xi, wi)[0] @ m3_moe._backward_wgrad_tie(xi, wi)[1][0]  # pylint: disable=protected-access
        ),
        argnums=(0, 1),
    )(x, w)
    v_ref, (dx_ref, dw_ref) = jax.value_and_grad(lambda xi, wi: jnp.sum(xi @ wi[0]), argnums=(0, 1))(x, w)
    np.testing.assert_allclose(float(v_tie), float(v_ref))
    np.testing.assert_allclose(np.asarray(dx_tie), np.asarray(dx_ref))
    np.testing.assert_allclose(np.asarray(dw_tie[0]), np.asarray(dw_ref[0]))

  def test_from_pyconfig_defaults_optional_moe_flags_on_minimal_namespace(self):
    """Minimal 8-field legacy `SimpleNamespace` stubs default optional optimization flags without AttributeError."""
    minimal_ns = SimpleNamespace(
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        capacity_factor=-1.0,
        ragged_buffer_factor=-1.0,
        moe_dropless_buffer_factor=-1.0,
        use_ragged_sort=False,
    )
    cfg = MoEConfig.from_pyconfig(minimal_ns)
    self.assertEqual(cfg.kernel, "gmm_v2")
    self.assertFalse(cfg.bwd_wgrad_overlap)
    self.assertFalse(cfg.ep_allgather_tc)
    self.assertFalse(cfg.fp8)
    self.assertEqual(cfg.ep_combine_mode, "auto")
    self.assertEqual(cfg.row_scale_placement, "tc")
    self.assertFalse(cfg.tc_ragged_3d_gmm)
    self.assertEqual(cfg.tc_ragged_flatten_block_size, 0)
    ex = m3_moe.MoEExecutor.from_settings(cfg, sharding=DefaultSharding())
    self.assertFalse(ex.bwd_wgrad_overlap)
    ex_resolved = m3_moe.resolve_executor(minimal_ns, DefaultSharding())
    self.assertEqual(ex_resolved, ex)
    cfg_on = MoEConfig.from_pyconfig(
        SimpleNamespace(
            **vars(minimal_ns),
            moe_bwd_wgrad_overlap=True,
            moe_ep_allgather_tc=True,
            moe_fp8=True,
            moe_ep_combine_mode="tensorcore",
            moe_row_scale_placement="sc",
            moe_tc_ragged_3d_gmm=True,
            moe_tc_ragged_flatten_block_size=128,
        )
    )
    self.assertTrue(cfg_on.bwd_wgrad_overlap)
    self.assertTrue(cfg_on.ep_allgather_tc)
    self.assertTrue(cfg_on.fp8)
    self.assertEqual(cfg_on.ep_combine_mode, "tensorcore")
    self.assertEqual(cfg_on.row_scale_placement, "sc")
    self.assertTrue(cfg_on.tc_ragged_3d_gmm)
    self.assertEqual(cfg_on.tc_ragged_flatten_block_size, 128)
    ex_on = m3_moe.MoEExecutor.from_settings(cfg_on, sharding=DefaultSharding())
    self.assertTrue(ex_on.bwd_wgrad_overlap)
    self.assertTrue(ex_on.ep_allgather_tc)
    self.assertTrue(ex_on.moe_fp8)
    self.assertEqual(ex_on.ep_combine_mode, "tensorcore")
    self.assertEqual(ex_on.row_scale_placement, "sc")
    self.assertTrue(ex_on.tc_3d_gmm)
    self.assertEqual(ex_on.tc_ragged_flatten_block_size, 128)
    with self.assertRaisesRegex(ValueError, "bwd_wgrad_overlap=True requires a non-dense kernel"):
      MoEConfig(kernel="dense", bwd_wgrad_overlap=True)
    with self.assertRaisesRegex(ValueError, "greater than or equal to 0"):
      MoEConfig.from_pyconfig(SimpleNamespace(**vars(minimal_ns), moe_tc_ragged_flatten_block_size=-128))

  def test_bwd_wgrad_overlap_requires_sparse_matmul_and_matches_dense_parity(self):
    """Verifies `moe_bwd_wgrad_overlap=True` rejects dense mode and matches dense fwd+bwd under slot-major combine."""
    with self.assertRaisesRegex(ValueError, "moe_bwd_wgrad_overlap=True requires sparse_matmul=True"):
      m3_moe.validate_moe_config(
          SimpleNamespace(num_experts=4, sparse_matmul=False, moe_bwd_wgrad_overlap=True),
          check_executor_backend=True,
      )
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2, "tensor": 1}, devices=jax.devices()[:4])
    x, weights, indices, _ = _make_routing_inputs(batch=2, length=16, embed=32, num_experts=4, top_k=2, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=32, mlp=16, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(311), x.shape, dtype=jnp.float32)
    ref_loss, ref_grads = jax.value_and_grad(
        lambda xi, wi, gui, dni: jnp.sum(m3_moe.DENSE.fused(xi, wi, indices, gui, dni) * cot),
        argnums=(0, 1, 2, 3),
    )(x, weights, w_gu_4d, wo)
    exec_opt = m3_moe.MoEExecutor(kind="gmm_v2", batch="fsdp", length="expert", experts="expert", bwd_wgrad_overlap=True)
    with jax.set_mesh(mesh):
      got_loss, got_grads = jax.jit(
          jax.value_and_grad(
              lambda xi, wi, gui, dni: jnp.sum(exec_opt.fused(xi, wi, indices, gui, dni) * cot),
              argnums=(0, 1, 2, 3),
          )
      )(x, weights, w_gu_4d, wo)
    np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
    for ga, gr in zip(got_grads, ref_grads, strict=True):
      np.testing.assert_allclose(np.asarray(ga), np.asarray(gr), rtol=1e-4, atol=1e-4)


class FP8AndTCRaggedMoETest(parameterized.TestCase):
  """Tests `ep_allgather_tc` / `moe_fp8` parity, replicated-token psum, dropped-slot bucket, and validation."""

  @parameterized.named_parameters(
      ("tc_bf16", True, False),
      ("tc_fp8", True, True),
      ("a2a_fp8", False, True),
  )
  def test_sharded_default_sharding_tc_and_fp8_forward_and_grad_parity(self, ep_allgather_tc: bool, moe_fp8: bool):
    """Verifies fwd + 4-way grad parity for TC-ragged BF16, TC-ragged FP8, and A2A FP8."""
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2, "tensor": 1}, devices=jax.devices()[:4])
    b, s, d, m, e, k = 2, 8, 64, 32, 4, 2
    x, weights, indices, _ = _make_routing_inputs(batch=b, length=s, embed=d, num_experts=e, top_k=k, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=e, embed=d, mlp=m, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(313), x.shape, dtype=jnp.float32)

    ref_loss, ref_grads = jax.value_and_grad(
        lambda xi, wi, gui, dni: jnp.sum(m3_moe.DENSE.fused(xi, wi, indices, gui, dni) * cot),
        argnums=(0, 1, 2, 3),
    )(x, weights, w_gu_4d, wo)
    ref_out = m3_moe.DENSE.fused(x, weights, indices, w_gu_4d, wo)

    exec_test = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch="fsdp",
        length="expert",
        experts="expert",
        ep_allgather_tc=ep_allgather_tc,
        moe_fp8=moe_fp8,
        bwd_wgrad_overlap=True,
        ragged_buffer_factor=1.5,
    )
    with jax.set_mesh(mesh):
      tok_shd = NamedSharding(mesh, P("fsdp", "expert", None))
      gu_shd = NamedSharding(mesh, P("expert", "fsdp", None, None))
      dn_shd = NamedSharding(mesh, P("expert", None, "fsdp"))
      xs = jax.device_put(x, tok_shd)
      ws = jax.device_put(weights, tok_shd)
      idxs = jax.device_put(indices, tok_shd)
      cots = jax.device_put(cot, tok_shd)
      gus = jax.device_put(w_gu_4d, gu_shd)
      dns = jax.device_put(wo, dn_shd)

      got_out = exec_test.fused(xs, ws, idxs, gus, dns)
      got_loss, got_grads = jax.jit(
          jax.value_and_grad(
              lambda xi, wi, gui, dni: jnp.sum(exec_test.fused(xi, wi, idxs, gui, dni) * cots),
              argnums=(0, 1, 2, 3),
          )
      )(xs, ws, gus, dns)

    if not moe_fp8:
      np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      for ga, gr in zip(got_grads, ref_grads, strict=True):
        np.testing.assert_allclose(np.asarray(ga), np.asarray(gr), rtol=1e-4, atol=1e-4)
    else:
      for name, ga, gr in zip(
          ("out", "dx", "dw", "dgu", "ddn"),
          (got_out, *got_grads),
          (ref_out, *ref_grads),
          strict=True,
      ):
        va = np.asarray(ga, dtype=np.float64).ravel()
        vr = np.asarray(gr, dtype=np.float64).ravel()
        cos = float(np.dot(va, vr) / (np.linalg.norm(va) * np.linalg.norm(vr) + 1e-12))
        self.assertGreater(cos, 0.99, msg=f"Low FP8 cosine similarity on {name}: {cos}")

  @parameterized.named_parameters(
      ("bf16_dropless", False, -1.0, -1.0),
      ("fp8_dropless", True, -1.0, -1.0),
      ("bf16_tight_rbf", False, 0.5, -1.0),
      ("bf16_capacity_factor", False, -1.0, 1.0),
  )
  def test_ep_allgather_tc_replicated_tokens_uses_local_psum(self, moe_fp8: bool, rbf: float, cf: float):
    """When `ep_axis` is absent from tokens (e.g. EPasCP decode S=1), skips token AG and matches identical replicas."""
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2, "tensor": 1}, devices=jax.devices()[:4])
    b, s, d, m, e, k = 4, 1, 64, 32, 4, 2
    x, weights, indices, _ = _make_routing_inputs(batch=b, length=s, embed=d, num_experts=e, top_k=k, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=e, embed=d, mlp=m, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(314), x.shape, dtype=jnp.float32)

    exec_test = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch="fsdp",
        length="expert",
        experts="expert",
        ep_allgather_tc=True,
        moe_fp8=moe_fp8,
        ragged_buffer_factor=rbf,
        capacity_factor=cf,
    )
    with jax.set_mesh(mesh):
      tok_shd = NamedSharding(mesh, P("fsdp", None, None))
      gu_shd = NamedSharding(mesh, P("expert", "fsdp", None, None))
      dn_shd = NamedSharding(mesh, P("expert", None, "fsdp"))
      xs = jax.device_put(x, tok_shd)
      ws = jax.device_put(weights, tok_shd)
      idxs = jax.device_put(indices, tok_shd)
      cots = jax.device_put(cot, tok_shd)
      gus = jax.device_put(w_gu_4d, gu_shd)
      dns = jax.device_put(wo, dn_shd)

      with mock.patch.object(
          m3_moe, "_ep_gather_tokens", side_effect=AssertionError("must not all-gather replicated tokens")
      ):
        got_out = jax.jit(lambda xi, wi, gui, dni: exec_test.fused(xi, wi, idxs, gui, dni))(xs, ws, gus, dns)
        got_loss, got_grads = jax.jit(
            jax.value_and_grad(
                lambda xi, wi, gui, dni: jnp.sum(exec_test.fused(xi, wi, idxs, gui, dni) * cots),
                argnums=(0, 1, 2, 3),
            )
        )(xs, ws, gus, dns)

    # All EP replicas must agree identically (no rank-dependent overflow divergence).
    shards = got_out.addressable_shards
    np.testing.assert_array_equal(np.asarray(shards[0].data), np.asarray(shards[1].data))
    np.testing.assert_array_equal(np.asarray(shards[2].data), np.asarray(shards[3].data))

    if rbf < 0.0 and cf < 0.0:
      ref_out = m3_moe.DENSE.fused(x, weights, indices, w_gu_4d, wo)
      ref_loss, ref_grads = jax.value_and_grad(
          lambda xi, wi, gui, dni: jnp.sum(m3_moe.DENSE.fused(xi, wi, indices, gui, dni) * cot),
          argnums=(0, 1, 2, 3),
      )(x, weights, w_gu_4d, wo)
      if not moe_fp8:
        np.testing.assert_allclose(float(got_loss), float(ref_loss), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
        for ga, gr in zip(got_grads, ref_grads, strict=True):
          np.testing.assert_allclose(np.asarray(ga), np.asarray(gr), rtol=1e-4, atol=1e-4)
      else:
        for name, ga, gr in zip(
            ("out", "dx", "dw", "dgu", "ddn"), (got_out, *got_grads), (ref_out, *ref_grads), strict=True
        ):
          va, vr = np.asarray(ga, dtype=np.float64).ravel(), np.asarray(gr, dtype=np.float64).ravel()
          cos = float(np.dot(va, vr) / (np.linalg.norm(va) * np.linalg.norm(vr) + 1e-12))
          # `dw` has only b * s * k = 8 elements at s=1 decode shape under e4m3/e5m2 rounding.
          min_cos = 0.98 if name == "dw" else 0.99
          self.assertGreater(cos, min_cos, msg=f"Low FP8 cosine on replicated {name}: {cos}")

  def test_ep_allgather_tc_invalid_slots_routed_past_shards_without_eviction_or_fp8_blowup(self):
    """Invalid (`-1`) slots route to bucket `num_experts`, preserving valid slots under tight `cap` and FP8 grads."""
    if jax.device_count() < 2:
      self.skipTest("Requires >= 2 devices.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 1}, devices=jax.devices()[:2])
    b, s, d, m, e, k = 1, 8, 64, 32, 4, 2
    x, weights, indices, _ = _make_routing_inputs(batch=b, length=s, embed=d, num_experts=e, top_k=k, dtype=jnp.float32)
    # Mark half the slots invalid (-1); remaining valid slots still fit comfortably in a tight buffer.
    indices_masked = indices.at[:, :4, :].set(-1)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=e, embed=d, mlp=m, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(315), x.shape, dtype=jnp.float32)

    ref_out = m3_moe.DENSE.fused(x, weights, indices_masked, w_gu_4d, wo)
    _, ref_grads = jax.value_and_grad(
        lambda xi, wi, gui, dni: jnp.sum(m3_moe.DENSE.fused(xi, wi, indices_masked, gui, dni) * cot),
        argnums=(0, 1, 2, 3),
    )(x, weights, w_gu_4d, wo)

    for moe_fp8 in (False, True):
      exec_tc = m3_moe.MoEExecutor(
          kind="gmm_v2",
          batch="fsdp",
          length="expert",
          experts="expert",
          ep_allgather_tc=True,
          moe_fp8=moe_fp8,
          ragged_buffer_factor=1.0,
      )
      with jax.set_mesh(mesh):
        got_out = exec_tc.fused(x, weights, indices_masked, w_gu_4d, wo)
        _, got_grads = jax.jit(
            jax.value_and_grad(
                lambda xi, wi, gui, dni, ex=exec_tc: jnp.sum(ex.fused(xi, wi, indices_masked, gui, dni) * cot),
                argnums=(0, 1, 2, 3),
            )
        )(x, weights, w_gu_4d, wo)
      if not moe_fp8:
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
        for ga, gr in zip(got_grads, ref_grads, strict=True):
          np.testing.assert_allclose(np.asarray(ga), np.asarray(gr), rtol=1e-4, atol=1e-4)
      else:
        for name, ga, gr in zip(
            ("out", "dx", "dw", "dgu", "ddn"), (got_out, *got_grads), (ref_out, *ref_grads), strict=True
        ):
          va, vr = np.asarray(ga, dtype=np.float64).ravel(), np.asarray(gr, dtype=np.float64).ravel()
          self.assertTrue(np.all(np.isfinite(va)))
          cos = float(np.dot(va, vr) / (np.linalg.norm(va) * np.linalg.norm(vr) + 1e-12))
          self.assertGreater(cos, 0.99, msg=f"Invalid-slot FP8 cosine degraded on {name}: {cos}")

  def test_packed_stable_sort_uint32_boundary_and_tc_config_validation(self):
    """Checks `packed_stable_sort` avoids uint32 wrap when `max_key=num_experts`, and `validate_moe_config` guards."""
    from maxtext.kernels.ragged import ragged_gather_tc  # pylint: disable=import-outside-toplevel

    # n=4 -> pos_bits=2; key=2**30 needs 31 bits -> 2+31=33 > 32 triggers tuple-sort fallback instead of wrapping to 0.
    keys = jnp.array([1 << 30, 1, 1 << 30, 0], dtype=jnp.int32)
    sorted_k, sorted_pos = ragged_gather_tc.packed_stable_sort(keys, max_key=1 << 30)
    np.testing.assert_array_equal(np.asarray(sorted_k), np.array([0, 1, 1 << 30, 1 << 30], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(sorted_pos), np.array([3, 1, 0, 2], dtype=np.int32))

    # validate_moe_config rejects kind='tokamax' (use_gmm_v2=False) with moe_fp8 / moe_ep_allgather_tc.
    for flag in ("moe_fp8", "moe_ep_allgather_tc"):
      with self.assertRaisesRegex(ValueError, "use_gmm_v2=True"):
        m3_moe.validate_moe_config(
            SimpleNamespace(
                num_experts=4,
                sparse_matmul=True,
                use_tokamax_gmm=True,
                use_gmm_v2=False,
                **{flag: True},
            ),
            check_executor_backend=True,
        )

    # validate_moe_config rejects no-op combinations when moe_ep_allgather_tc=False.
    with self.assertRaisesRegex(ValueError, "moe_tc_ragged_3d_gmm=True requires moe_ep_allgather_tc=True"):
      m3_moe.validate_moe_config(
          SimpleNamespace(
              num_experts=4,
              sparse_matmul=True,
              use_tokamax_gmm=True,
              use_gmm_v2=True,
              moe_ep_allgather_tc=False,
              moe_tc_ragged_3d_gmm=True,
          ),
          check_executor_backend=True,
      )
    with self.assertRaisesRegex(ValueError, "moe_tc_ragged_flatten_block_size > 0 requires moe_ep_allgather_tc=True"):
      m3_moe.validate_moe_config(
          SimpleNamespace(
              num_experts=4,
              sparse_matmul=True,
              use_tokamax_gmm=True,
              use_gmm_v2=True,
              moe_ep_allgather_tc=False,
              moe_tc_ragged_flatten_block_size=256,
          ),
          check_executor_backend=True,
      )
    # Valid combination reuses existing `moe_tc_ragged_3d_gmm` into `MoEExecutor.tc_3d_gmm`.
    valid_cfg = SimpleNamespace(
        num_experts=4,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_ep_allgather_tc=True,
        moe_tc_ragged_3d_gmm=True,
        moe_tc_ragged_flatten_block_size=0,
    )
    m3_moe.validate_moe_config(valid_cfg, check_executor_backend=True)
    self.assertTrue(m3_moe.moe_from_config(valid_cfg).tc_3d_gmm)

    # Verify tc_3d_gmm=False strictly sets keep_3d=False even when d_dim is 2048-aligned on mocked TPU.
    from maxtext.kernels.ragged import ragged_sort_tc  # pylint: disable=import-outside-toplevel

    seen_sort_kw: list[dict[str, object]] = []

    def _fake_sort(x_in, idx_in, num_exp, topk, ep_ax, ep_sz, cap, **kw):
      del topk, ep_ax, ep_sz
      seen_sort_kw.append(kw)
      gs = jnp.zeros((num_exp,), dtype=jnp.int32).at[0].set(idx_in.size)
      routing = SimpleNamespace(
          token_ids_sorted=jnp.zeros((cap,), dtype=jnp.int32),
          slot_order=jnp.arange(cap, dtype=jnp.int32),
          start=jnp.int32(0),
          count=jnp.int32(idx_in.size),
          windowed=True,
          num_out_tokens=x_in.shape[0],
      )
      return jnp.zeros((cap, x_in.shape[1]), dtype=x_in.dtype), gs, jnp.arange(idx_in.size, dtype=jnp.int32), routing

    mesh_1 = create_mesh(ici={"fsdp": 1, "expert": 1, "tensor": 1}, devices=jax.devices()[:1])
    x_2048 = jnp.zeros((1, 2, 2048), dtype=jnp.bfloat16)
    w_2048 = jnp.ones((1, 2, 1), dtype=jnp.bfloat16)
    i_2048 = jnp.zeros((1, 2, 1), dtype=jnp.int32)
    gu_2048 = jnp.zeros((2, 2048, 256), dtype=jnp.bfloat16)
    dn_2048 = jnp.zeros((2, 128, 2048), dtype=jnp.bfloat16)
    exec_no3d = m3_moe.MoEExecutor(kind="gmm_v2", ep_allgather_tc=True, tc_3d_gmm=False)
    with (
        jax.set_mesh(mesh_1),
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(ragged_sort_tc, "ring_ragged_sort_tc", side_effect=_fake_sort),
        mock.patch.object(ragged_sort_tc, "tc_buffer_row_weights", return_value=jnp.ones((2,), dtype=jnp.float32)),
        mock.patch.object(ragged_sort_tc, "ring_ragged_unsort_tc", return_value=jnp.zeros((2, 2048), dtype=jnp.bfloat16)),
        mock.patch.object(
            m3_moe,
            "_gmm_fp8_or_ref",
            side_effect=lambda lhs, rhs, gs, dt, **kw: jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=dt),
        ),
    ):
      _ = exec_no3d.fused(x_2048, w_2048, i_2048, gu_2048, dn_2048)
    self.assertEqual(len(seen_sort_kw), 1)
    self.assertFalse(seen_sort_kw[0]["keep_3d"])
    self.assertEqual(seen_sort_kw[0]["max_key"], 2)

  def test_gmm_fp8_or_ref_uses_upstream_tiling_and_bf16_2d_grouped_matmul(self):
    """`_gmm_fp8_or_ref` avoids deprecated fork heuristic tiling and routes 2D BF16 to `grouped_matmul`."""
    from maxtext.kernels.megablox import ops as megablox_ops  # pylint: disable=import-outside-toplevel

    lhs_2d = jnp.zeros((256, 2560), dtype=jnp.bfloat16)
    rhs_2d = jnp.zeros((2, 2560, 1280), dtype=jnp.bfloat16)
    gs = jnp.array([128, 128], dtype=jnp.int32)

    # 1. 2D BF16 (moe_fp8=False, out_is_3d=False) routes directly to `grouped_matmul`.
    seen_gm: list[dict[str, object]] = []

    def _fake_gm(lhs, rhs, group_sizes, **kw):
      del group_sizes
      seen_gm.append(kw)
      return jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=kw["preferred_element_type"])

    with (
        mock.patch.object(m3_moe, "grouped_matmul", side_effect=_fake_gm),
        mock.patch.object(megablox_ops, "gmm", side_effect=AssertionError("2D BF16 should not call megablox_ops.gmm")),
    ):
      out = m3_moe._gmm_fp8_or_ref(  # pylint: disable=protected-access
          lhs_2d, rhs_2d, gs, jnp.bfloat16, moe_fp8=False, is_tpu=True, out_is_3d=False, backend="gmm_v2"
      )
    self.assertEqual(out.shape, (256, 1280))
    self.assertEqual(len(seen_gm), 1)
    self.assertEqual(seen_gm[0]["backend"], "gmm_v2")

    # 2. FP8 (2D) and 3D pass explicit tiling with use_gmm_v2_heuristic_tiling=False (upstream/fuser route).
    seen_mblx: list[dict[str, object]] = []

    def _fake_mblx(lhs, rhs, group_sizes, **kw):
      del group_sizes
      seen_mblx.append(kw)
      out_shape = (lhs.shape[0], rhs.shape[2] // 128, 128) if kw.get("out_is_3d") else (lhs.shape[0], rhs.shape[2])
      return jnp.zeros(out_shape, dtype=kw["preferred_element_type"])

    with mock.patch.object(megablox_ops, "gmm", side_effect=_fake_mblx):
      _ = m3_moe._gmm_fp8_or_ref(  # pylint: disable=protected-access
          lhs_2d, rhs_2d, gs, jnp.bfloat16, moe_fp8=True, is_tpu=True, out_is_3d=False
      )
      lhs_3d = jnp.zeros((256, 16, 128), dtype=jnp.bfloat16)
      rhs_3d = jnp.zeros((2, 2048, 256), dtype=jnp.bfloat16)
      _ = m3_moe._gmm_fp8_or_ref(  # pylint: disable=protected-access
          lhs_3d, rhs_3d, gs, jnp.bfloat16, moe_fp8=False, is_tpu=True, out_is_3d=False
      )
    self.assertEqual(len(seen_mblx), 2)
    for kw in seen_mblx:
      self.assertFalse(kw["use_gmm_v2_heuristic_tiling"])
      self.assertTrue(kw["use_gmm_v2"])
      self.assertEqual(len(kw["tiling"]), 9)
    # 2D FP8 (256, 2560, 1280) -> explicit upstream tiles (256, 640, 640, 256, 640, 640, 256, 640, 640).
    self.assertEqual(seen_mblx[0]["tiling"], (256, 640, 640, 256, 640, 640, 256, 640, 640))
    # 3D (256, 2048, 256) -> 1024-aligned k tile so megablox/ops.py routes to upstream fuser.
    self.assertEqual(seen_mblx[1]["tiling"], (256, 1024, 256, 256, 256, 1024, 256, 1024, 256))
    self.assertEqual(
        megablox_ops._gmm_route(  # pylint: disable=protected-access
            3, False, False, SimpleNamespace(tile_m=256, tile_k=1024, tile_n=256), False, k_dim=2048, in_fwd=True
        ),
        "fuser",
    )
    self.assertEqual(
        megablox_ops._gmm_route(  # pylint: disable=protected-access
            2, False, False, SimpleNamespace(tile_m=256, tile_k=640, tile_n=640), False, in_fwd=True
        ),
        "upstream",
    )

  def test_on_tensor_core_tags_dense_without_compute_on_call(self):
    """`on_tensor_core` stamps `_xla_compute_type="dense"` directly without an outlined `compute_on` `kCall`."""

    def _add_one(x: jax.Array) -> jax.Array:
      return x + jnp.asarray(1.0, dtype=x.dtype)

    self.assertIs(m3_moe.on_tensor_core(_add_one, enabled=False), _add_one)
    wrapped = m3_moe.on_tensor_core(_add_one, enabled=True)
    x = jnp.zeros((8,), dtype=jnp.float32)
    hlo = jax.jit(wrapped).lower(x).as_text("hlo")
    self.assertIn('_xla_compute_type="dense"', hlo)
    self.assertNotIn("compute_on", hlo)
    np.testing.assert_allclose(np.asarray(jax.jit(wrapped)(x)), np.ones((8,), dtype=np.float32))

  @parameterized.named_parameters(
      ("single_overflow_round", 1.25),
      ("multi_overflow_rounds", 0.5),
  )
  def test_a2a_fp8_dropless_overflow_backward_matches_dense_parity(self, dbf: float):
    """A2A FP8 with `dropless_buffer_factor > 0` keeps weights unquantized across `cond` overflow boundaries."""
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; got {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2, "tensor": 1}, devices=jax.devices()[:4])
    # On TPU, `recv_buf_len` rounds up to `_TOKAMAX_M_ALIGN=256`, so size `s` large enough that
    # `recv_buf_len < ep_size * num_slots` and overflow rounds genuinely trace and execute on both CPU and TPU.
    is_tpu = m3_kernels.is_tpu_mesh(mesh)
    b, s, d, m, e, k = 2, (512 if is_tpu else 8), 64, 32, 4, 2
    x, weights, _, _ = _make_routing_inputs(batch=b, length=s, embed=d, num_experts=e, top_k=k, dtype=jnp.float32)
    # Skew all slots onto shard 0's experts (0, 1) so overflow rounds actually execute in forward & backward.
    indices = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (b, s, k))
    wi_0, wi_1, wo = _make_expert_weights(num_experts=e, embed=d, mlp=m, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)
    cot = jax.random.normal(jax.random.key(316), x.shape, dtype=jnp.float32)

    ref_out = m3_moe.DENSE.fused(x, weights, indices, w_gu_4d, wo)
    _, ref_grads = jax.value_and_grad(
        lambda xi, wi, gui, dni: jnp.sum(m3_moe.DENSE.fused(xi, wi, indices, gui, dni) * cot),
        argnums=(0, 1, 2, 3),
    )(x, weights, w_gu_4d, wo)

    exec_a2a_fp8 = m3_moe.MoEExecutor(
        kind="gmm_v2",
        batch="fsdp",
        length="expert",
        experts="expert",
        ep_allgather_tc=False,
        moe_fp8=True,
        dropless_buffer_factor=dbf,
    )
    with jax.set_mesh(mesh):
      tok_shd = NamedSharding(mesh, P("fsdp", "expert", None))
      gu_shd = NamedSharding(mesh, P("expert", "fsdp", None, None))
      dn_shd = NamedSharding(mesh, P("expert", None, "fsdp"))
      xs = jax.device_put(x, tok_shd)
      ws = jax.device_put(weights, tok_shd)
      idxs = jax.device_put(indices, tok_shd)
      cots = jax.device_put(cot, tok_shd)
      gus = jax.device_put(w_gu_4d, gu_shd)
      dns = jax.device_put(wo, dn_shd)

      vg_fn = jax.jit(
          jax.value_and_grad(
              lambda xi, wi, gui, dni: jnp.sum(exec_a2a_fp8.fused(xi, wi, idxs, gui, dni) * cots),
              argnums=(0, 1, 2, 3),
          )
      )
      self.assertIn("conditional", vg_fn.lower(xs, ws, gus, dns).as_text("hlo"))
      got_out = exec_a2a_fp8.fused(xs, ws, idxs, gus, dns)
      _, got_grads = vg_fn(xs, ws, gus, dns)

    for name, ga, gr in zip(
        ("out", "dx", "dw", "dgu", "ddn"),
        (got_out, *got_grads),
        (ref_out, *ref_grads),
        strict=True,
    ):
      va = np.asarray(ga, dtype=np.float64).ravel()
      vr = np.asarray(gr, dtype=np.float64).ravel()
      self.assertTrue(np.all(np.isfinite(va)), msg=f"Non-finite values in {name}")
      cos = float(np.dot(va, vr) / (np.linalg.norm(va) * np.linalg.norm(vr) + 1e-12))
      self.assertGreater(cos, 0.99, msg=f"Low A2A FP8 overflow cosine on {name}: {cos}")

  def test_ep_allgather_tc_rejects_ungated_and_post_norm(self):
    """`ep_allgather_tc` raises `NotImplementedError` for ungated experts or `post_expert_norm_weight`."""
    mesh_1 = create_mesh(ici={"fsdp": 1, "expert": 1, "tensor": 1}, devices=jax.devices()[:1])
    x, weights, indices, _ = _make_routing_inputs(batch=1, length=4, embed=32, num_experts=2, top_k=1, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=2, embed=32, mlp=16, dtype=jnp.float32)
    norm_w = jnp.ones((2, 32), dtype=jnp.float32)
    exec_tc = m3_moe.MoEExecutor(kind="gmm_v2", ep_allgather_tc=True)
    with jax.set_mesh(mesh_1):
      with self.assertRaisesRegex(NotImplementedError, "gated experts without post_expert_norm_weight"):
        exec_tc.ungated(x, weights, indices, wi_0, wo)
      with self.assertRaisesRegex(NotImplementedError, "gated experts without post_expert_norm_weight"):
        m3_moe._sharded_grouped(  # pylint: disable=protected-access
            x,
            weights,
            indices,
            (wi_0, wi_1, wo),
            fused=False,
            num_experts=2,
            activation=jax.nn.silu,
            swiglu_limit=None,
            executor=exec_tc,
            gated=True,
            post_norm_weight=norm_w,
        )

  def test_ep_allgather_tc_forwards_custom_gated_activation(self):
    """`ep_allgather_tc` forwards custom `gated_activation` callbacks identically to `DENSE`."""
    if jax.device_count() < 2:
      self.skipTest("Requires >= 2 devices.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 1}, devices=jax.devices()[:2])
    x, weights, indices, _ = _make_routing_inputs(batch=1, length=8, embed=32, num_experts=4, top_k=2, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=32, mlp=16, dtype=jnp.float32)
    w_gu_4d = jnp.stack([wi_0, wi_1], axis=2)

    def _custom_act(gate: jax.Array, up: jax.Array) -> jax.Array:
      return jax.nn.relu(gate) * (up + 0.5)

    ref_out = m3_moe.DENSE.fused(x, weights, indices, w_gu_4d, wo, gated_activation=_custom_act)
    default_out = m3_moe.DENSE.fused(x, weights, indices, w_gu_4d, wo)
    self.assertGreater(float(jnp.max(jnp.abs(ref_out - default_out))), 1e-2)

    exec_tc = m3_moe.MoEExecutor(kind="gmm_v2", batch="fsdp", length="expert", experts="expert", ep_allgather_tc=True)
    with jax.set_mesh(mesh):
      got_out = exec_tc.fused(x, weights, indices, w_gu_4d, wo, gated_activation=_custom_act)
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)

  def test_resolve_tc_flatten_block_size_respects_vmem_capacity_and_dtype(self):
    """`_resolve_tc_flatten_block_size` scales its VMEM cap with `pltpu.get_tpu_info()` and dtype itemsize."""
    from jax.experimental.pallas import tpu as pltpu  # pylint: disable=import-outside-toplevel

    # 1024 * 4096 * 2 (bf16) * 4 = 32 MiB: fits in 64 MiB VMEM (56 MiB budget), exceeds 32 MiB VMEM (28 MiB budget).
    with mock.patch.object(pltpu, "get_tpu_info", return_value=SimpleNamespace(vmem_capacity_bytes=64 * 1024 * 1024)):
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              1024, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.bfloat16, use_3d_gmm=False
          ),
          1024,
      )
      # Same block in float32 needs 64 MiB > 56 MiB budget -> disabled.
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              1024, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.float32, use_3d_gmm=False
          ),
          0,
      )
    with mock.patch.object(pltpu, "get_tpu_info", return_value=SimpleNamespace(vmem_capacity_bytes=32 * 1024 * 1024)):
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              1024, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.bfloat16, use_3d_gmm=False
          ),
          0,
      )
      # 512 * 4096 * 2 * 4 = 16 MiB <= 28 MiB budget -> allowed.
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              512, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.bfloat16, use_3d_gmm=False
          ),
          512,
      )
    with mock.patch.object(pltpu, "get_tpu_info", return_value=SimpleNamespace(vmem_capacity_bytes=16 * 1024 * 1024)):
      # 512 * 4096 * 2 * 4 = 16 MiB > 14 MiB budget -> disabled; 256 -> 8 MiB <= 14 MiB -> allowed.
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              512, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.bfloat16, use_3d_gmm=False
          ),
          0,
      )
      self.assertEqual(
          m3_moe._resolve_tc_flatten_block_size(  # pylint: disable=protected-access
              256, total_ag_tokens=4096, cap=4096, d_dim=4096, dtype=jnp.bfloat16, use_3d_gmm=False
          ),
          256,
      )

  def test_executor_post_init_validates_tc_and_fp8_invariants(self):
    """Direct `MoEExecutor(...)` construction enforces the same TC/FP8 invariants as `MoEConfig`."""
    for kind in ("dense", "ragged_dot", "tokamax"):
      with self.assertRaisesRegex(ValueError, "requires kind='gmm_v2'"):
        m3_moe.MoEExecutor(kind=kind, ep_allgather_tc=True)
      with self.assertRaisesRegex(ValueError, "requires kind='gmm_v2'"):
        m3_moe.MoEExecutor(kind=kind, moe_fp8=True)
    with self.assertRaisesRegex(ValueError, "ep_combine_mode must be"):
      m3_moe.MoEExecutor(kind="gmm_v2", ep_combine_mode="invalid")
    with self.assertRaisesRegex(ValueError, "row_scale_placement must be"):
      m3_moe.MoEExecutor(kind="gmm_v2", row_scale_placement="invalid")
    for bad_blk in (-128, True, 1.5):
      with self.assertRaisesRegex(ValueError, "tc_ragged_flatten_block_size must be a non-negative int"):
        m3_moe.MoEExecutor(
            kind="gmm_v2",
            ep_allgather_tc=True,
            tc_ragged_flatten_block_size=bad_blk,  # type: ignore[arg-type]
        )
    for kind in ("dense", "gmm_v2"):
      with self.assertRaisesRegex(ValueError, "tc_3d_gmm=True requires ep_allgather_tc=True"):
        m3_moe.MoEExecutor(kind=kind, tc_3d_gmm=True)
      with self.assertRaisesRegex(ValueError, "tc_ragged_flatten_block_size > 0 requires ep_allgather_tc=True"):
        m3_moe.MoEExecutor(kind=kind, tc_ragged_flatten_block_size=128)
    valid = m3_moe.MoEExecutor(
        kind="gmm_v2",
        ep_allgather_tc=True,
        moe_fp8=True,
        ep_combine_mode="tensorcore",
        row_scale_placement="sc",
        tc_3d_gmm=True,
        tc_ragged_flatten_block_size=128,
    )
    self.assertEqual(valid.tc_ragged_flatten_block_size, 128)


_FP4_E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32
)


def _make_mxfp4_weight(num_experts, in_dim, out_dim, *, seed, scale_dtype=jnp.float8_e8m0fnu):
  """Builds an expert-major MXFP4 `QArray` `(E, in, out)` and its independently dequantized float32 weight."""
  rng = np.random.default_rng(seed)
  blocks_u8 = rng.integers(0, 256, size=(num_experts, out_dim, in_dim // 2), dtype=np.uint8)
  scales_u8 = rng.integers(122, 130, size=(num_experts, out_dim, in_dim // 32), dtype=np.uint8)
  qvalue = jax.lax.bitcast_convert_type(jnp.asarray(blocks_u8), jnp.float4_e2m1fn)
  qvalue = qvalue.reshape(num_experts, out_dim, in_dim).swapaxes(1, 2)
  scale = jax.lax.bitcast_convert_type(jnp.asarray(scales_u8), jnp.float8_e8m0fnu).swapaxes(1, 2).astype(scale_dtype)
  nibbles = np.stack([blocks_u8 & 0x0F, blocks_u8 >> 4], axis=-1).reshape(num_experts, out_dim, in_dim)
  scale_f32 = np.repeat(np.exp2(scales_u8.astype(np.float32) - 127.0), 32, axis=-1)
  ref = (_FP4_E2M1_VALUES[nibbles] * scale_f32).swapaxes(1, 2)
  return qwix.QArray(qvalue=qvalue, scale=scale), jnp.asarray(ref)


class W4A16MXFP4Test(parameterized.TestCase):
  """W4A16 MXFP4 (`float4_e2m1fn` + block-32 scales) forward path through `routed_experts_ungated`."""

  def _inputs(self, scale_dtype=jnp.float8_e8m0fnu):
    x, weights, indices, _ = _make_routing_inputs(batch=4, length=4, embed=64, num_experts=4, top_k=2, dtype=jnp.bfloat16)
    up_q, up_ref = _make_mxfp4_weight(4, 64, 64, seed=1, scale_dtype=scale_dtype)
    down_q, down_ref = _make_mxfp4_weight(4, 64, 64, seed=2, scale_dtype=scale_dtype)
    norm_w = 1.0 + 0.25 * jax.random.normal(jax.random.key(3), (4, 64), dtype=jnp.float32)
    return x, weights.astype(jnp.float32), indices, up_q, down_q, up_ref, down_ref, norm_w

  def _mesh_ctx(self, ep, tp=1):
    if ep == 0:
      return contextlib.nullcontext()
    n = jax.device_count()
    if n < ep * tp:
      self.skipTest(f"Requires >= {ep * tp} JAX devices.")
    fsdp = n // (ep * tp)
    devices = jax.devices()[: fsdp * ep * tp]
    return jax.set_mesh(create_mesh(ici={"fsdp": fsdp, "expert": ep, "tensor": tp}, devices=devices))

  @parameterized.named_parameters(
      ("dense_e8m0fnu", "dense", 0, 1, jnp.float8_e8m0fnu),
      ("gmm_v2_ep2_bf16_scale", "gmm_v2", 2, 1, jnp.bfloat16),
      ("gmm_v2_tp2", "gmm_v2", 1, 2, jnp.float8_e8m0fnu),
  )
  def test_cpu_parity_matches_offline_dequantized_bf16(self, kind, ep, tp, scale_dtype):
    x, weights, indices, up_q, down_q, up_ref, down_ref, norm_w = self._inputs(scale_dtype)
    np.testing.assert_array_equal(
        np.asarray(m3_moe._dequantize_mxfp4(up_q.qvalue, up_q.scale, jnp.float32)),  # pylint: disable=protected-access
        np.asarray(up_ref),
    )
    ex = m3_moe.MoEExecutor(kind, batch="expert", experts="expert", mlp="tensor")
    with self._mesh_ctx(ep, tp):
      for nw in (None, norm_w):
        ref_ex = m3_moe.RAGGED_DOT if kind == "dense" and nw is None else ex
        got = jax.jit(lambda u, d, n: ex.ungated(x, weights, indices, u, d, post_expert_norm_weight=n))(up_q, down_q, nw)
        ref = jax.jit(lambda u, d, n, r=ref_ex: r.ungated(x, weights, indices, u, d, post_expert_norm_weight=n))(
            up_ref.astype(jnp.bfloat16), down_ref.astype(jnp.bfloat16), nw
        )
        self.assertEqual(got.dtype, jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(got.astype(jnp.float32)), np.asarray(ref.astype(jnp.float32)))

  @parameterized.named_parameters(
      ("dense", "dense", 0, False),
      ("gmm_v2_ep2", "gmm_v2", 2, False),
      ("gmm_v2_ep2_overlap", "gmm_v2", 2, True),
  )
  def test_grad_through_quantized_weights_raises_not_implemented(self, kind, ep, bwd_wgrad_overlap):
    x, weights, indices, up_q, down_q, up_ref, down_ref, norm_w = self._inputs()
    ex = m3_moe.MoEExecutor(kind, batch="expert", experts="expert", mlp="tensor", bwd_wgrad_overlap=bwd_wgrad_overlap)

    def _w_nw_grads(executor, up_in, dn_in):
      return jax.jit(
          jax.grad(
              lambda w_in, nw: jnp.sum(executor.ungated(x, w_in, indices, up_in, dn_in, post_expert_norm_weight=nw)),
              argnums=(0, 1),
          )
      )(weights, norm_w)

    def _nw_grad(executor, up_in, dn_in):
      return jax.jit(
          jax.grad(lambda nw: jnp.sum(executor.ungated(x, weights, indices, up_in, dn_in, post_expert_norm_weight=nw)))
      )(norm_w)

    def _w_grad_no_norm(executor, up_in, dn_in):
      return jax.jit(jax.grad(lambda w_in: jnp.sum(executor.ungated(x, w_in, indices, up_in, dn_in))))(weights)

    _, ref_nw_grad = _w_nw_grads(m3_moe.RAGGED_DOT, up_q, down_q)
    up_bf16, dn_bf16 = up_ref.astype(jnp.bfloat16), down_ref.astype(jnp.bfloat16)
    with self._mesh_ctx(ep):
      for fn, arg in (
          (lambda x_in: jnp.sum(ex.ungated(x_in, weights, indices, up_q, down_q, post_expert_norm_weight=norm_w)), x),
          (lambda u_in: jnp.sum(ex.ungated(x, weights, indices, u_in, down_q, post_expert_norm_weight=norm_w)), up_q),
          (lambda d_in: jnp.sum(ex.ungated(x, weights, indices, up_q, d_in, post_expert_norm_weight=norm_w)), down_q),
      ):
        with self.assertRaisesRegex(NotImplementedError, "forward-only"):
          jax.jit(jax.grad(fn))(arg)
      got_w_grad, got_nw_grad = _w_nw_grads(ex, up_q, down_q)
      ref_w_grad, _ = _w_nw_grads(ex, up_bf16, dn_bf16)
      ref_w_no_norm = _w_grad_no_norm(m3_moe.RAGGED_DOT if kind == "dense" else ex, up_bf16, dn_bf16)
      np.testing.assert_allclose(np.asarray(got_nw_grad), np.asarray(ref_nw_grad), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(_nw_grad(ex, up_q, down_q)), np.asarray(ref_nw_grad), rtol=1e-5, atol=1e-5)
      np.testing.assert_array_equal(np.asarray(got_w_grad), np.asarray(ref_w_grad))
      np.testing.assert_allclose(
          np.asarray(_w_grad_no_norm(ex, up_q, down_q)), np.asarray(ref_w_no_norm), rtol=1e-5, atol=1e-5
      )

  def test_validation_errors(self):
    x, weights, indices, up_q, down_q, _, _, norm_w = self._inputs()
    bad_cases = [
        (dataclasses.replace(up_q, zero_point=jnp.zeros_like(up_q.scale)), down_q, None, "zero_point=None"),
        (dataclasses.replace(up_q, qtype=jnp.int4), down_q, None, "qtype"),
        (dataclasses.replace(up_q, qtype="int4"), down_q, None, "qtype"),
        (qwix.QArray(qvalue=up_q.qvalue.astype(jnp.bfloat16), scale=up_q.scale), down_q, None, "float4_e2m1fn"),
        (qwix.QArray(qvalue=up_q.qvalue, scale=up_q.scale.astype(jnp.float16)), down_q, None, "scale dtype"),
        (qwix.QArray(qvalue=up_q.qvalue, scale=up_q.scale[:, :1]), down_q, None, "scale shape"),
        (up_q, down_q, norm_w[:, :32], "post_expert_norm_weight must have shape"),
    ]
    for up_in, dn_in, nw, pattern in bad_cases:
      with self.assertRaisesRegex(ValueError, pattern):
        m3_moe.RAGGED_DOT.ungated(x, weights, indices, up_in, dn_in, post_expert_norm_weight=nw)
    with self.assertRaisesRegex(ValueError, "post_expert_norm_eps must be > 0"):
      m3_moe.DENSE.ungated(x, weights, indices, up_q, down_q, post_expert_norm_weight=norm_w, post_expert_norm_eps=0.0)
    down_k48 = qwix.QArray(
        qvalue=jnp.zeros((4, 48, 64), jnp.float4_e2m1fn), scale=jnp.ones((4, 1, 64), jnp.float8_e8m0fnu)
    )
    with self.assertRaisesRegex(ValueError, "divisible by block_size"):
      m3_moe.DENSE.ungated(x, weights, indices, jnp.zeros((4, 64, 48), jnp.bfloat16), down_k48)
    bad_gmm_q = qwix.QArray(qvalue=up_q.qvalue, scale=up_q.scale[:, :1])
    with self.assertRaisesRegex(ValueError, "scale shape"):
      m3_moe.grouped_matmul(jnp.ones((4, 64), jnp.bfloat16), bad_gmm_q, jnp.ones((4,), jnp.int32))
    if jax.device_count() < 2:
      self.skipTest("Requires >= 2 JAX devices for TP-straddle validation.")
    up_m, _ = _make_mxfp4_weight(4, 64, 32, seed=5)
    down_m, _ = _make_mxfp4_weight(4, 32, 64, seed=6)
    mesh = create_mesh(ici={"fsdp": 1, "expert": 1, "tensor": 2}, devices=jax.devices()[:2])
    with jax.set_mesh(mesh), self.assertRaisesRegex(ValueError, "straddle tensor-parallel shards"):
      _sharded_ungated_executor().ungated(x, weights, indices, up_m, down_m)
    with self._mesh_ctx(2):
      with self.assertRaisesRegex(NotImplementedError, "moe_fp8"):
        m3_moe.MoEExecutor("gmm_v2", batch="expert", experts="expert", mlp="tensor", moe_fp8=True).ungated(
            x, weights, indices, up_q, down_q
        )
      with self.assertRaisesRegex(NotImplementedError, "ep_allgather_tc"):
        m3_moe.MoEExecutor("gmm_v2", batch="expert", experts="expert", mlp="tensor", ep_allgather_tc=True).ungated(
            x, weights, indices, up_q, down_q
        )

  def test_qwix_quantize_mxfp4_qtype_and_f32_activation_parity(self):
    import tokamax  # pylint: disable=import-outside-toplevel

    x, weights, indices, _, _, _, _, norm_w = self._inputs()
    up_src, down_src, _ = _make_ungated_weights(num_experts=4, embed=64, mlp=64, seed=19)
    q_kw = {"qtype": "mxfp4", "channelwise_axes": (0, 2), "tiled_axes": {1: 32}, "scale_dtype": jnp.float8_e8m0fnu}
    up_q, down_q = (qwix.quantize(w.astype(jnp.bfloat16), **q_kw) for w in (up_src, down_src))
    self.assertEqual(up_q.qtype, "mxfp4")
    up_ref_f32 = m3_moe._dequantize_mxfp4(up_q.qvalue, up_q.scale, jnp.float32)  # pylint: disable=protected-access
    down_ref_f32 = m3_moe._dequantize_mxfp4(down_q.qvalue, down_q.scale, jnp.float32)  # pylint: disable=protected-access

    for kind, ep in (("dense", 0), ("ragged_dot", 0), ("gmm_v2", 2)):
      ex = m3_moe.MoEExecutor(kind, batch="expert", experts="expert", mlp="tensor")
      with self._mesh_ctx(ep):
        got_bf16 = jax.jit(lambda u, d, n, ex=ex: ex.ungated(x, weights, indices, u, d, post_expert_norm_weight=n))(
            up_q, down_q, norm_w
        )
        ref_bf16 = jax.jit(lambda u, d, n, ex=ex: ex.ungated(x, weights, indices, u, d, post_expert_norm_weight=n))(
            up_ref_f32.astype(jnp.bfloat16), down_ref_f32.astype(jnp.bfloat16), norm_w
        )
        self.assertEqual(got_bf16.dtype, jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(got_bf16, dtype=np.float32), np.asarray(ref_bf16, dtype=np.float32))

        got_f32 = jax.jit(lambda xi, wi, u, d, n, ex=ex: ex.ungated(xi, wi, indices, u, d, post_expert_norm_weight=n))(
            x.astype(jnp.float32), weights, up_q, down_q, norm_w
        )
        ref_f32 = jax.jit(lambda xi, wi, u, d, n, ex=ex: ex.ungated(xi, wi, indices, u, d, post_expert_norm_weight=n))(
            x.astype(jnp.float32), weights, up_ref_f32, down_ref_f32, norm_w
        )
        self.assertEqual(got_f32.dtype, jnp.float32)
        np.testing.assert_allclose(np.asarray(got_f32), np.asarray(ref_f32), rtol=1e-5, atol=1e-5)

    # Verify TPU W4A16 dispatch normalizes qtype="mxfp4" -> float4_e2m1fn and routes fp32/HIGHEST via gmm_v2.
    seen = []

    def _fake_mxfp4_tokamax(lhs, rhs, group_sizes, *, precision=None, preferred_element_type, implementation):
      del group_sizes, implementation
      seen.append(("tokamax", rhs.qtype, jax.config.jax_default_matmul_precision, precision))
      return jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=preferred_element_type)

    def _fake_mxfp4_gmm_v2(
        *, lhs, rhs, group_sizes, rhs_scale, preferred_element_type, maybe_quantize_lhs, rhs_quant_dtype
    ):
      del group_sizes
      seen.append(
          ("gmm_v2", rhs_quant_dtype, jax.config.jax_default_matmul_precision, rhs_scale.shape, maybe_quantize_lhs)
      )
      return jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=preferred_element_type)

    gs = jnp.array([2, 2, 2, 2], dtype=jnp.int32)
    up_dtype_qtype = dataclasses.replace(up_q, qtype=jnp.dtype(jnp.float4_e2m1fn))
    with (
        mock.patch.object(tokamax, "ragged_dot", side_effect=_fake_mxfp4_tokamax),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=_fake_mxfp4_gmm_v2),
    ):
      m3_moe.grouped_matmul(jnp.ones((8, 64), jnp.bfloat16), up_q, gs, backend="tokamax", is_tpu=True)
      m3_moe.grouped_matmul(jnp.ones((8, 64), jnp.float32), up_q, gs, backend="tokamax", is_tpu=True)
      m3_moe.grouped_matmul(jnp.ones((8, 64), jnp.bfloat16), up_dtype_qtype, gs, backend="tokamax", is_tpu=True)
      m3_moe.grouped_matmul(
          jnp.ones((8, 64), jnp.bfloat16), up_q, gs, backend="tokamax", is_tpu=True, precision=jax.lax.Precision.HIGHEST
      )
    self.assertEqual(seen[0][0], "tokamax")
    self.assertIs(seen[0][1], jnp.float4_e2m1fn)
    self.assertNotEqual(seen[0][2], "float32")
    self.assertEqual(seen[0][3], jax.lax.Precision.DEFAULT)
    self.assertEqual(seen[1][0], "gmm_v2")
    self.assertIs(seen[1][1], jnp.float4_e2m1fn)
    self.assertEqual(seen[1][2], "float32")
    self.assertEqual(seen[1][3], (4, 2, 1, 64))
    self.assertFalse(seen[1][4])
    self.assertEqual(seen[2][0], "tokamax")
    self.assertIs(seen[2][1], jnp.float4_e2m1fn)
    self.assertEqual(seen[3][0], "gmm_v2")
    self.assertIs(seen[3][1], jnp.float4_e2m1fn)
    self.assertEqual(seen[3][2], "float32")

  def test_tpu7x_aot_lowers_mosaic_tpu_v2_gmm_inside_shard_map(self):
    from jax.experimental.topologies import get_topology_desc  # pylint: disable=import-outside-toplevel

    os.environ.setdefault("ALLOW_MULTIPLE_LIBTPU_LOAD", "1")
    try:
      devs = get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1").devices
    except Exception as exc:  # pylint: disable=broad-exception-caught
      self.skipTest(f"Virtual tpu7x:2x2x1 topology unavailable: {exc}")
    num_experts, embed, mlp, batch, length, top_k = 8, 256, 512, 2 * len(devs), 64, 2
    tok = P(("data", "fsdp", "expert"), None, None)
    up_spec, dn_spec = P("expert", None, "tensor"), P("expert", "tensor", None)

    def _sds(mesh, shape, dtype, spec):
      return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    def _q_sds(mesh, k_dim, n_dim, qtype, spec):
      return qwix.QArray(
          qvalue=_sds(mesh, (num_experts, k_dim, n_dim), jnp.float4_e2m1fn, spec),
          scale=_sds(mesh, (num_experts, k_dim // 32, n_dim), jnp.float8_e8m0fnu, spec),
          qtype=qtype,
      )

    for kind, ep, tp, act_dtype, qtype in (
        ("gmm_v2", 1, 1, jnp.bfloat16, None),
        ("tokamax", 2, 1, jnp.bfloat16, None),
        ("gmm_v2", 2, 1, jnp.float32, "mxfp4"),
        ("tokamax", 2, 2, jnp.bfloat16, "mxfp4"),
    ):
      with self.subTest(kind=kind, ep=ep, tp=tp, act_dtype=act_dtype, qtype=qtype):
        mesh = create_mesh(ici={"fsdp": len(devs) // (ep * tp), "expert": ep, "tensor": tp}, devices=devs)
        abstract_args = (
            _sds(mesh, (batch, length, embed), act_dtype, tok),
            _sds(mesh, (batch, length, top_k), jnp.float32, tok),
            _sds(mesh, (batch, length, top_k), jnp.int32, tok),
            _q_sds(mesh, embed, mlp, qtype, up_spec),
            _q_sds(mesh, mlp, embed, qtype, dn_spec),
            _sds(mesh, (num_experts, embed), jnp.float32, P("expert", None)),
        )
        ex = m3_moe.MoEExecutor(kind, batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor")
        with jax.set_mesh(mesh):
          lowered = jax.jit(
              lambda x_in, w_in, idx_in, up_in, dn_in, nw_in, ex=ex: ex.ungated(
                  x_in, w_in, idx_in, up_in, dn_in, post_expert_norm_weight=nw_in
              )
          ).lower(*abstract_args)
          compiled = lowered.compile()
        stablehlo = lowered.as_text()
        self.assertRegex(stablehlo, r"sdy\.manual_computation|shard_map")
        self.assertGreaterEqual(stablehlo.count("@tpu_custom_call"), 2)
        self.assertIn("f4E2M1FN", stablehlo)
        self.assertIn("f8E8M0FNU", stablehlo)
        weight_ag = [
            ln
            for ln in compiled.as_text().splitlines()
            if _ALL_GATHER_OP_RE.search(ln) and re.search(r"(f4e2m1fn|f8e8m0fnu|f32)\[[0-9,]+\]", ln)
        ]
        self.assertEmpty(weight_ag, msg=f"Expected zero weight all-gather on EP={ep}, TP={tp}; got {weight_ag}")


def _compile_ep_exchange_vjp(mesh, ax, sp, m_out, is_tpu, x_d, cot_d, c_d):
  """Compiles a minimal EP ragged exchange VJP shard_map computation."""

  @jax.jit
  @functools.partial(jax.shard_map, mesh=mesh, in_specs=(sp, sp, P()), out_specs=(sp, sp), check_vma=True)
  def _fn(xl, cl, cm):
    ex_op = m3_moe._ep_ragged_exchange  # pylint: disable=protected-access
    kw = {"is_tpu": is_tpu, "zero_unwritten_fwd": True, "zero_unwritten_bwd": True}
    y, vjp_fn = jax.vjp(lambda a: ex_op(a, m_out, cm, jax.lax.axis_index(ax), ax, **kw), xl)
    return y, vjp_fn(cl)[0]

  return _fn.lower(x_d, cot_d, c_d).compile()


class MultiAxisEPExecutionTest(parameterized.TestCase):
  """Multi-axis EP execution, TPU ragged exchange compatibility, explicit restore, and sequence HLO."""

  _HLO_SEQ_AG_RE = re.compile(r"dimensions=\{[^}]*\b1\b")
  _CACHE: dict[str, tuple] = {}

  @classmethod
  def tearDownClass(cls):
    cls._CACHE.clear()

  @staticmethod
  def _dv(m, spec, *arrs):
    return [jax.device_put(a, NamedSharding(m, spec)) for a in arrs]

  @staticmethod
  def _strat(fn):
    class _S(DefaultSharding):

      def map_axis(self, axis, tensor_name, tensor_type):
        res = fn(axis, tensor_name, tensor_type)
        return super().map_axis(axis, tensor_name, tensor_type) if res is ... else res

    return _S()

  @classmethod
  def _get_dense_bundle(cls):
    if "b" not in cls._CACHE:
      x, w, idx, p = _make_routing_inputs(batch=4, length=4, embed=8, num_experts=4, top_k=2, seed=301)
      w0, w1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, dtype=jnp.float32, seed=302)
      w_gu, (up, dn, nw) = jnp.stack([w0, w1], axis=2), _make_ungated_weights(num_experts=4, embed=8, mlp=6, seed=303)
      cot = jax.random.normal(jax.random.key(304), x.shape, dtype=jnp.float32)
      (_, ys), gs = cls._bundle_vg(m3_moe.DENSE, x, w, idx, w0, w1, wo, w_gu, up, dn, nw, cot)
      cls._CACHE["b"] = ((x, w, idx, p, w0, w1, wo, w_gu, up, dn, nw, cot), ys, gs)
    return cls._CACHE["b"]

  def _m(self, ici, n=4, explicit=False):
    return create_mesh(ici=ici, devices=self.devices[:n], explicit=explicit)

  def _ok(self, got, ref):
    for g, r in zip(got, ref, strict=True) if isinstance(got, (tuple, list)) else ((got, ref),):
      self.assertLess(float(jnp.max(jnp.abs(g - r))), 1e-4)

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 JAX devices; found {jax.device_count()}.")
    self.devices = jax.devices()[:4]

  @staticmethod
  def _bundle_vg(ex_fn, xi, wi, idx, w0, w1, wo, gu, u, d, nw, ct):
    def _loss(a, bw, a0, a1, ao, agu, au, ad, anw):
      yg, yf, yu = ex_fn(a, bw, idx, a0, a1, ao), ex_fn.fused(a, bw, idx, agu, ao), ex_fn.ungated(a, bw, idx, au, ad)
      yn = ex_fn.ungated(a, bw, idx, au, ad, post_expert_norm_weight=anw, post_expert_norm_eps=1e-6)
      return jnp.sum((yg + yf + yu + yn) * ct), (yg, yf, yu, yn)

    return jax.jit(jax.value_and_grad(_loss, argnums=tuple(range(9)), has_aux=True))(xi, wi, w0, w1, wo, gu, u, d, nw)

  @staticmethod
  def _fused_vg(ex_fn, x, w, idx, gu, wo, cot):
    def _loss(xi, wi, g, d):
      return jnp.sum((y := ex_fn.fused(xi, wi, idx, g, d)) * cot), y

    return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(x, w, gu, wo)

  @parameterized.named_parameters(
      ("ep1_tp2", {"fsdp": 2, "expert": 1, "tensor": 2}, ("data", "fsdp", "expert"), "expert", "tensor", "context"),
      ("fsdp_x_ep", {"fsdp": 2, "expert": 2}, ("data", "fsdp", "expert"), ("fsdp", "expert"), None, "context"),
  )
  def test_multi_axis_ep_and_ep1_fwd_bwd_parity_with_and_without_norm(self, ici, batch_ax, exp_ax, mlp_ax, len_ax):
    (x, w, idx, _, w0, w1, wo, gu, u, d, nw, cot), ref_ys, ref_grads = self._get_dense_bundle()
    ex = m3_moe.MoEExecutor(kind="gmm_v2", batch=batch_ax, experts=exp_ax, mlp=mlp_ax, length=len_ax)
    with jax.set_mesh(self._m(ici)):
      (_, got_ys), got_grads = self._bundle_vg(ex, x, w, idx, w0, w1, wo, gu, u, d, nw, cot)
    self._ok((*got_ys, *got_grads), (*ref_ys, *ref_grads))

  def test_multi_axis_ep_variants_fwd_and_negative_controls(self):
    Ex, ((x, w, idx, _, w0, w1, wo, gu, *_), ref_ys, _) = m3_moe.MoEExecutor, self._get_dense_bundle()
    fe, ce = ("fsdp", "expert"), ("context", "expert")
    c0 = ({"fsdp": 2, "expert": 2}, ("data", "fsdp"), fe, None, ce)
    c1 = ({"fsdp": 2, "expert": 1, "tensor": 2}, ("data", "fsdp", "expert"), fe, "tensor", None)
    for ici, bax, eax, mx, lax in (c0, c1):
      with jax.set_mesh(self._m(ici)):
        self._ok(jax.jit(Ex("gmm_v2", batch=bax, experts=eax, mlp=mx, length=lax).fused)(x, w, idx, gu, wo), ref_ys[1])
    m_fe, m_et = self._m({"fsdp": 2, "expert": 2}), self._m({"expert": 2, "tensor": 2})
    with jax.set_mesh(m_fe):
      ex_fe = Ex("gmm_v2", batch=("data", "fsdp", "expert"), experts=fe)
      bad_y = jax.jit(lambda a: ex_fe(x, w, idx, a, w1, wo))(jnp.roll(w0, 1, 0))
    self.assertGreater(float(jnp.max(jnp.abs(bad_y - ref_ys[0]))), 1e-3)
    b0 = Ex("gmm_v2", batch=("data", "fsdp"), experts=fe, length=ce)
    b1 = Ex("gmm_v2", batch="data", experts=("expert", "tensor"), mlp="tensor")
    b2 = Ex("gmm_v2", batch=("data", "fsdp", "expert"), experts=fe, weight_experts="expert")
    xs_s, xs_f = (x[:2, :3], w[:2, :3], idx[:2, :3]), (x, w, idx)
    for m, msg, fn, xs in ((m_fe, "disjointly", b0, xs_s), (m_et, "disjoint", b1, xs_f), (m_fe, "all active", b2, xs_f)):
      with jax.set_mesh(m), self.assertRaisesRegex(ValueError, msg):
        jax.jit(fn)(*xs, w0, w1, wo)

  def test_multi_axis_ep_extra_ep_seq_fallback_parity(self):
    x, w, idx, _ = _make_routing_inputs(batch=1, length=6, embed=4, num_experts=4, top_k=2, seed=305)
    w0, w1, wo = _make_expert_weights(num_experts=4, embed=4, mlp=4, dtype=jnp.float32, seed=306)
    gu, cot = jnp.stack([w0, w1], axis=2), jax.random.normal(jax.random.key(307), x.shape, dtype=jnp.float32)
    (_, ref_y), ref_g = self._fused_vg(m3_moe.DENSE, x, w, idx, gu, wo, cot)
    ex = m3_moe.MoEExecutor("gmm_v2", batch=("data", "fsdp", "expert"), experts=("expert", "tensor"), length="context")
    with jax.set_mesh(self._m({"context": 2, "tensor": 2})):
      (_, got_y), got_g = self._fused_vg(ex, x, w, idx, gu, wo, cot)
    self.assertEqual(tuple(got_y.sharding.spec)[:2], (None, "context"))
    self._ok((got_y, *got_g), (ref_y, *ref_g))

  def test_multi_axis_ep_tpu_exchange_nan_empty_3d_tiling(self):
    counts = jnp.array([[1, 2, 0, 1], [0, 2, 1, 0], [2, 0, 1, 1], [1, 1, 1, 0]], dtype=jnp.int32)
    c1 = ({"fsdp": 2, "expert": 2}, ("fsdp", "expert"), 1024, jnp.bfloat16)
    c2 = ({"expert": 2, "tensor": 2}, ("expert", "tensor"), 16, jnp.float32)
    k0, k1 = jax.random.key(311), jax.random.key(312)
    for ici, ax, emb, dt in (c1, c2):
      with self.subTest(ep_axis=ax, embed=emb):
        m, sp = self._m(ici), P(ax, None)
        ex_in, ex_cot = self._dv(m, sp, jax.random.normal(k0, (16, emb), dt), jax.random.normal(k1, (24, emb), dt))
        (c_d,) = self._dv(m, P(), counts)
        self.assertEqual(m3_moe._can_tile_ra2a_3d(ex_in), emb % 1024 == 0 and jnp.dtype(dt).itemsize >= 2)  # pylint: disable=protected-access
        p1 = mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=_cpu_ragged_all_to_all_ref)
        with jax.set_mesh(m):
          with p1, mock.patch.object(jax.lax, "empty", side_effect=_nan_empty) as spy:
            got_y, got_dx = _compile_ep_exchange_vjp(m, ax, sp, 6, True, ex_in, ex_cot, c_d)(ex_in, ex_cot, c_d)
            self.assertGreater(spy.call_count, 0)
          ref_y, ref_dx = _compile_ep_exchange_vjp(m, ax, sp, 6, False, ex_in, ex_cot, c_d)(ex_in, ex_cot, c_d)
        for got, ref in ((got_y, ref_y), (got_dx, ref_dx)):
          self.assertTrue(bool(jnp.all(jnp.isfinite(got))))
          np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

  def test_multi_axis_ep_dispatch_round_nan_empty_overflow_and_capacity(self):
    Ex, mp, fk = m3_moe.MoEExecutor, mock.patch.object, MockedTPULoweringContractTest
    x, weights, _, _ = _make_routing_inputs(batch=4, length=3, embed=4, num_experts=8, top_k=2, seed=313)
    raw = [[[-1, -1], [0, 1], [0, 2]], [[0, 1], [0, 3], [0, 4]], [[0, 2], [0, 5], [0, 6]], [[0, 1], [1, 7], [-1, 2]]]
    indices = jnp.array(raw, dtype=jnp.int32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=8, embed=4, mlp=4, dtype=jnp.float32, seed=314)
    w_gu, cot = jnp.stack([wi_0, wi_1], axis=2), jax.random.normal(jax.random.key(315), x.shape, dtype=jnp.float32)
    kw = {"kind": "gmm_v2", "batch": ("data", "fsdp", "expert"), "experts": ("fsdp", "expert")}
    ex_drop, ex_ov = Ex(**kw, dropless_buffer_factor=0.0), Ex(**kw, dropless_buffer_factor=1.5)
    ex_cap, ex_r = Ex(**kw, capacity_factor=0.75), Ex("ragged_dot", capacity_factor=0.75)
    with jax.set_mesh(self._m({"fsdp": 2, "expert": 2})), contextlib.ExitStack() as stk:
      stk.enter_context(mp(m3_kernels, "is_tpu_mesh", return_value=True))
      stk.enter_context(mp(m3_moe, "_can_use_sparsecore_ragged_sort", return_value=False))
      stk.enter_context(mp(gmm_v2, "gmm_v2", side_effect=fk._fake_gmm_f))  # pylint: disable=protected-access
      stk.enter_context(mp(tgmm_v2, "tgmm_v2", side_effect=fk._fake_tgmm_f))  # pylint: disable=protected-access
      stk.enter_context(mp(jax.lax, "ragged_all_to_all", side_effect=_cpu_ragged_all_to_all_ref))
      empty_spy = stk.enter_context(mp(jax.lax, "empty", side_effect=_nan_empty))

      def _ov_loss(xi, wi, gui, dni):
        yd, yo = jax.lax.stop_gradient(ex_drop.fused(xi, wi, indices, gui, dni)), ex_ov.fused(xi, wi, indices, gui, dni)
        return jnp.sum(yo * cot), (yd, yo)

      (_, (y_drop, y_ov)), grads_tpu = jax.jit(jax.value_and_grad(_ov_loss, range(4), has_aux=True))(x, weights, w_gu, wo)
      self.assertGreater(empty_spy.call_count, 0)
      with mp(jnp, "argsort", wraps=jnp.argsort) as cap_sort_spy:
        y_cap = jax.jit(ex_cap.fused)(x, weights, indices, w_gu, wo)
      self.assertEqual(cap_sort_spy.call_count, 6)
    dense_y, ref_cap = jax.jit(lambda *xs: (m3_moe.DENSE.fused(*xs), ex_r.fused(*xs)))(x, weights, indices, w_gu, wo)
    self.assertTrue(all(bool(jnp.all(jnp.isfinite(a))) for a in (y_drop, y_ov, *grads_tpu)))
    self._ok((y_drop, y_ov, y_cap), (dense_y, dense_y, ref_cap))

  def test_multi_axis_ep_explicit_restore_natural_and_forced(self):
    x, w, idx, probs, w0, w1, wo, w_gu, _, _, _, cot = self._get_dense_bundle()[0]

    def _ref(xi, wi, a, b, c):
      return jnp.sum((y := xi + m3_moe.DENSE(xi, wi, idx, a, b, c)) * cot), y

    (_, ref_y), ref_g = jax.jit(jax.value_and_grad(_ref, argnums=(0, 1, 2, 3, 4), has_aux=True))(x, w, w0, w1, wo)
    c1 = ({"expert": 2, "tensor": 2}, ("data", "fsdp", "expert"), ("expert", "tensor"), P("expert", None, None), True)
    c2 = ({"fsdp": 2, "expert": 2}, ("data", "fsdp", "expert"), ("fsdp", "expert"), P(None, None, None), False)
    for ici, batch_ax, exp_ax, tok_spec, full_chk in (c1, c2):
      m_exp, w_spec = self._m(ici, explicit=True), P(exp_ax, None, None)
      ex = m3_moe.MoEExecutor(kind="gmm_v2", batch=batch_ax, experts=exp_ax, length="context")
      xd, wd, ix, pd, cd = self._dv(m_exp, tok_spec, x, w, idx, probs, cot)
      u0, u1, uo, ug = self._dv(m_exp, w_spec, w0, w1, wo) + self._dv(m_exp, P(exp_ax, None, None, None), w_gu)

      def _forced(xi, wi, pi, fi, a, b, c, fn=ex, dc=cd):
        y = xi + fn(xi, jnp.zeros_like(wi), None, a, b, c, forced_routed_experts=fi, router_probs=pi, norm_topk_prob=True)
        return jnp.sum(y * dc), y

      def _nat(xi, wi, ii, pi, a, b, c, g, fn=ex, c_d=cd, f_fn=_forced):
        y = xi + fn(xi, wi, ii, a, b, c)
        return jnp.sum(y * c_d), (y, xi + fn.fused(xi, wi, ii, g, c), f_fn(xi, wi, pi, ii, a, b, c)[1])

      with jax.set_mesh(m_exp):
        if full_chk:
          (_, ys_n), gn = jax.jit(jax.value_and_grad(_nat, (0, 1, 4, 5, 6), True))(xd, wd, ix, pd, u0, u1, uo, ug)
          (_, yf), gf = jax.jit(jax.value_and_grad(_forced, (0, 4, 5, 6), True))(xd, wd, pd, ix, u0, u1, uo)
          c_a = (tok_spec, (*ys_n, yf, gf[0], gn[0], gn[1]), (*(ref_y,) * 4, ref_g[0], ref_g[0], ref_g[1]))
          chks = [c_a, (w_spec, (*gn[2:], *gf[1:]), (*ref_g[2:], *ref_g[2:]))]
        else:
          chks = [(tok_spec, jax.jit(_nat)(xd, wd, ix, pd, u0, u1, uo, ug)[1], (ref_y,) * 3)]
      for sp, gs, rs in chks:
        for got, want in zip(gs, rs):
          self.assertEqual(got.sharding.spec, sp)
          self._ok(got, want)

  def test_multi_axis_ep_sequence_ag_free_hlo(self):
    def _ags(t: str) -> list[str]:
      rs = (l.split("=", 1)[1] for l in t.splitlines() if "=" in l)
      return [r for r in rs if _ALL_GATHER_OP_RE.search(r) and self._HLO_SEQ_AG_RE.search(r)]

    b, fe, et = ("data", "fsdp", "expert"), ("fsdp", "expert"), ("expert", "tensor")
    ec, nc, ct = ("expert", "context"), (None, "context"), {"context": 2, "tensor": 2}
    c0 = ("ep_cp_comp", {"fsdp": 2, "expert": 2}, ("data", "fsdp"), fe, ("context", "expert"), fe, fe, (4, 8, 4), fe, 0)
    c1 = ("size1_no_ag", {"context": 2, "expert": 2, "tensor": 1}, b, et, "context", ec, "expert", (4, 8, 4), ec, 0)
    c2 = ("extra_ep_s6", ct, b, et, "context", nc, "tensor", (2, 6, 4), nc, 0)
    c3 = ("extra_ep_s8", ct, b, et, "context", (None, ("context", "tensor")), "tensor", (2, 8, 4), nc, 1)
    for nm, ici, b_ax, e_ax, l_ax, tok_ax, gu_ax, shp, exp_p, exp_ag in (c0, c1, c2, c3):
      with self.subTest(hlo_case=nm):
        m, ex = self._m(ici), m3_moe.MoEExecutor(kind="gmm_v2", batch=b_ax, experts=e_ax, length=l_ax)
        w0i, z0 = jnp.full(shp[:2] + (2,), 0.5), jnp.zeros(shp[:2] + (2,), jnp.int32)
        xi, wi, ii = self._dv(m, P(*tok_ax, None), jax.random.normal(jax.random.key(325), shp), w0i, z0)
        (gu,) = self._dv(m, P(gu_ax, None, None, None), jax.random.normal(jax.random.key(326), (4, 4, 2, 4)))
        (dn,) = self._dv(m, P(gu_ax, None, None), jax.random.normal(jax.random.key(327), (4, 4, 4)))

        def _seq_ags(fn, xs=(xi, wi, ii, gu, dn), **kw):
          return _ags(jax.jit(fn, **kw).lower(*xs).compile().as_text() or "")

        with jax.set_mesh(m):
          comp = jax.jit(ex.fused).lower(xi, wi, ii, gu, dn).compile()
          self.assertLen(_ags(comp.as_text() or ""), exp_ag)
          self.assertEqual(tuple(comp(xi, wi, ii, gu, dn).sharding.spec)[:2], exp_p)
          if nm == "ep_cp_comp":
            self.assertEmpty(_seq_ags(jax.grad(lambda a, bw, bi, g, d, fn=ex: jnp.sum(fn.fused(a, bw, bi, g, d)))))
            self.assertNotEmpty(_seq_ags(ex.fused, out_shardings=NamedSharding(m, P("fsdp", None, None))))

  def test_multi_axis_ep_filters_size1_axes(self):
    Ex, ((x, w, idx, _, _, _, wo, gu, *_), ref_ys, _) = m3_moe.MoEExecutor, self._get_dense_bundle()
    b, fe, et = ("data", "fsdp", "expert"), ("fsdp", "expert"), ("expert", "tensor")
    p_a2a = mock.patch.object(jax.lax, "all_to_all", wraps=jax.lax.all_to_all)
    p_wsc = mock.patch.object(jax.lax, "with_sharding_constraint", wraps=jax.lax.with_sharding_constraint)
    c0 = ("s1_ep", {"fsdp": 2, "expert": 1, "tensor": 2}, fe, "tensor", None, "fsdp")
    c1 = ("s1_ag", {"context": 2, "expert": 2, "tensor": 1}, et, None, "context", "expert")
    for nm, ici, eax, mx, lax, exp_ax in (c0, c1):
      with self.subTest(nm), jax.set_mesh(self._m(ici)), p_a2a as sp, p_wsc as wc:
        jax.jit(Ex(kind="gmm_v2", batch=b, experts=eax, mlp=mx, length=lax).fused).lower(x, w, idx, gu, wo)
      self.assertTrue(sp.call_args_list and all(c.args[1] == exp_ax for c in sp.call_args_list))
      if nm == "s1_ag":
        self.assertEqual(wc.call_count, 0)
    with self.subTest("s1_ep_tp_overlap"), jax.set_mesh(self._m({"expert": 2, "tensor": 1}, n=2)):
      self._ok(jax.jit(Ex(kind="gmm_v2", batch="data", experts=et, mlp="tensor").fused)(x, w, idx, gu, wo), ref_ys[1])

  def test_from_settings_weight_vs_activation_experts_split(self):
    (x, w, idx, _, w0, w1, wo, *_), ref_ys, _ = self._get_dense_bundle()
    Ex, ref_y, cfg = m3_moe.MoEExecutor, ref_ys[0], MoEConfig(kernel="gmm_v2")
    ep_dp = m3_sharding.EPasDP(compound_fsdp_ep=True)
    ca, cb = ({"fsdp": 2, "expert": 2}, 4, False, "expert"), ({"fsdp": 2, "expert": 1}, 2, True, None)
    for ici, nd, exp_m, want in (ca, cb):
      with jax.set_mesh(self._m(ici, n=nd, explicit=exp_m)):
        ex_c = Ex.from_settings(cfg, sharding=ep_dp)
        self.assertEqual((ex_c.experts, ex_c.weight_experts), (want, ("fsdp", "expert")))
        with self.assertRaisesRegex(NotImplementedError, "at most one mesh axis"):
          jax.jit(ex_c)(x, w, idx, w0, w1, wo)
    with jax.set_mesh(self._m({"fsdp": 1, "expert": 2}, n=2)):
      self._ok(jax.jit(Ex.from_settings(cfg, sharding=ep_dp))(x, w, idx, w0, w1, wo), ref_y)
    et, ts = ("expert", "tensor"), "tensor_sequence"
    sh = self._strat(lambda ax, _n, _t: et if ax == "experts" else (ts if ax == "expert_mlp" else ...))
    ex_eq, m_et = Ex.from_settings(cfg, sharding=sh), self._m({"expert": 2, "tensor": 2})
    self.assertIsNone(ex_eq.weight_experts)
    with jax.set_mesh(m_et), mock.patch.object(jax.lax, "all_to_all", wraps=jax.lax.all_to_all) as sp:
      jax.jit(ex_eq)(x, w, idx, w0, w1, wo).block_until_ready()
    self.assertTrue(any(c.args[1] == et for c in sp.call_args_list))
    act_only = self._strat(lambda ax, _n, tt: None if (ax == "experts" and tt == m3_moe.TensorType.WEIGHT) else ...)
    for exp_m in (False, True):
      m2, m1 = self._m({"expert": 2}, n=2, explicit=exp_m), self._m({"expert": 1}, n=1, explicit=exp_m)
      a2 = self._dv(m2, P("expert", None, None), x, w, idx) + self._dv(m2, P(None, None, None), w0, w1, wo)
      with jax.set_mesh(m2):
        ex_m2 = Ex.from_settings(cfg, sharding=act_only)
        self.assertEqual((ex_m2.experts, ex_m2.weight_experts), ("expert", ()))
        with self.assertRaisesRegex(ValueError, "must include all active"):
          jax.jit(ex_m2)(*a2)
      with jax.set_mesh(m1):
        ex_m1 = Ex.from_settings(cfg, sharding=act_only)
        self.assertEqual(ex_m1.experts, None if exp_m else "expert")
        a1 = self._dv(m1, P(None, None, None), x, w, idx, w0, w1, wo) if exp_m else (x, w, idx, w0, w1, wo)
        self._ok(jax.jit(ex_m1)(*a1), ref_y)
        if exp_m:
          for sym in (DefaultSharding(), m3_sharding.EPasDP(compound_fsdp_ep=False)):
            ex_sym = Ex.from_settings(cfg, sharding=sym)
            self.assertEqual((ex_sym.experts, ex_sym.weight_experts), (None, None))

  def test_qwen3_8_experts_direct_weight_only_and_multi_axis(self):
    fe = ("fsdp", "expert")
    eq_fsdp = self._strat(lambda ax, _n, _t: fe if ax == "experts" else (None if ax == "expert_embed" else ...))
    Q38, (x, w, idx, *_) = modeling_qwen3_8_flash_next.Qwen3_8Experts, self._get_dense_bundle()[0]
    q_kw = {"num_experts": 4, "emb_dim": 8, "moe_mlp_dim": 4, "dtype": jnp.float32, "weight_dtype": jnp.float32}
    with jax.set_mesh(self._m({"fsdp": 2, "expert": 2})):
      q_bad = Q38(**q_kw, sharding=m3_sharding.EPasDP(compound_fsdp_ep=True), executor=None, rngs=nnx.Rngs(0))
      self.assertEqual((q_bad.executor.experts, q_bad.executor.weight_experts), ("expert", fe))
      with self.assertRaisesRegex(NotImplementedError, "at most one mesh axis"):
        nnx.jit(lambda m, a, i, wt: m(a, i, wt))(q_bad, x, idx, w)
      q_ok = Q38(**q_kw, sharding=eq_fsdp, executor=None, rngs=nnx.Rngs(0))
      self.assertEqual((q_ok.executor.experts, q_ok.executor.weight_experts), (fe, None))
      got_q, ref_q = nnx.jit(lambda m, a, i, wt: (m(a, i, wt), m.reference_forward(a, i, wt)))(q_ok, x, idx, w)
    self._ok(got_q, ref_q)

  def test_ep_allgather_tc_multi_axis_and_size1_leading_axis(self):
    Ex, (x, w, idx, _, w0, w1, wo, w_gu, *_, cot) = m3_moe.MoEExecutor, self._get_dense_bundle()[0]
    (_, ref_y), ref_g = self._fused_vg(m3_moe.DENSE, x, w, idx, w_gu, wo, cot)
    ex_m = Ex(kind="gmm_v2", batch=("data", "fsdp", "expert"), experts=("expert", "tensor"), ep_allgather_tc=True)
    with jax.set_mesh(self._m({"expert": 2, "tensor": 2})), self.assertRaisesRegex(NotImplementedError, "active expert"):
      jax.jit(ex_m.fused)(x, w, idx, w_gu, wo)
    ex_s1 = Ex(kind="gmm_v2", batch=("data", "fsdp", "expert"), experts=("context", "expert"), ep_allgather_tc=True)
    m_s1, ag_fn = self._m({"context": 1, "expert": 2}, n=2), m3_moe._ep_gather_tokens  # pylint: disable=protected-access
    with jax.set_mesh(m_s1), mock.patch.object(m3_moe, "_ep_gather_tokens", wraps=ag_fn) as sp:
      (_, got_y), got_g = self._fused_vg(ex_s1, x, w, idx, w_gu, wo, cot)
    self.assertTrue(sp.call_args_list and all(c.args[1] == "expert" for c in sp.call_args_list))
    self._ok((got_y, *got_g), (ref_y, *ref_g))
    ce, ic = ("context", "expert"), jnp.broadcast_to(jnp.array([0, 1], jnp.int32), (1, 2, 2))
    ex_c = Ex("gmm_v2", batch="data", length=ce, experts="expert", ep_allgather_tc=True, capacity_factor=1.0)
    ref_c = jax.jit(Ex("dense", capacity_factor=1.0))(x[:1, :2], w[:1, :2], ic, w0, w1, wo)
    with jax.set_mesh(self._m({"context": 2, "expert": 2})):
      got_c = jax.jit(ex_c)(x[:1, :2], w[:1, :2], ic, w0, w1, wo)
    self.assertGreater(float(jnp.max(jnp.abs(ref_c[:, 0]))), 1e-3)
    np.testing.assert_array_equal(np.asarray(got_c[:, 1]), 0.0)
    self._ok(got_c, ref_c)


if __name__ == "__main__":
  absltest.main()
