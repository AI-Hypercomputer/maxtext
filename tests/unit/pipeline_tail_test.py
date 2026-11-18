# Copyright 2023–2026 Google LLC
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

"""Unit tests for token-sharded PipelineTailHead, decoder/train integration, and MoE LB site counts."""

import os
import types
import unittest

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import DecoderBlockType, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers.pipeline_tail import (
    PipelineTail,
    PipelineTailHead,
    apply_output_head_fn,
    masked_token_xent_sums,
    num_moe_lb_loss_sites,
)
from maxtext.models import models
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import EPS, MAXTEXT_CONFIGS_DIR

BASE_YML = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")


def _init_config(*extra_args: str):
  """Initializes a tiny CPU-friendly MaxText configuration."""
  base_args = [
      "",
      BASE_YML,
      "run_name=pipeline_tail_unit_test",
      "base_output_directory=/tmp/maxtext_pipeline_tail_test",
      "dataset_type=synthetic",
      "enable_checkpointing=False",
      "dtype=float32",
      "weight_dtype=float32",
      "matmul_precision=highest",
      "enable_dropout=False",
      "dropout_rate=0.0",
  ]
  return pyconfig.initialize(base_args + list(extra_args))


def _make_mesh(cfg) -> Mesh:
  devices_array = maxtext_utils.create_device_mesh(cfg)
  return Mesh(devices_array, cfg.mesh_axes)


def _make_stage0_to_token_rows_fn(mesh: Mesh, num_stages: int):
  """Builds the stage-0 `[mb, L, D]` -> token-sharded `[S * mb, L // S, D]` redistribution."""
  stage_in_spec = P(None, "fsdp", None, None)
  rows_spec = P(("stage", "fsdp"), None, None)

  @jax.custom_vjp
  def scatter_stage0_to_rows(y_by_stage: jax.Array) -> jax.Array:
    """`y_by_stage` has shape `[S, mb, L, D]` sharded on `('stage', 'fsdp', None, None)`."""

    def _fwd_map(local_y):
      # local_y: [1, mb_local, L, D] on stage s
      stage_idx = jax.lax.axis_index("stage")
      y0 = jnp.where(stage_idx == 0, local_y[0], jnp.zeros_like(local_y[0]))
      mb_local, seq_len, emb_dim = y0.shape
      # Split sequence across S stages: [mb_local, S, L // S, D] -> [S, mb_local, L // S, D]
      chunks = jnp.transpose(
          jnp.reshape(y0, (mb_local, num_stages, seq_len // num_stages, emb_dim)),
          (1, 0, 2, 3),
      )
      # Scatter dimension 0 across 'stage' -> [1, mb_local, L // S, D], squeezed to [mb_local, L // S, D]
      scattered = jax.lax.psum_scatter(chunks, "stage", scatter_dimension=0, tiled=True)
      return scattered[0]

    return jax.shard_map(
        _fwd_map,
        mesh=mesh,
        in_specs=P("stage", "fsdp", None, None),
        out_specs=rows_spec,
        check_vma=False,
    )(y_by_stage)

  def _fwd(y_by_stage):
    return scatter_stage0_to_rows(y_by_stage), y_by_stage.shape

  def _bwd(in_shape, dy_rows):
    _, _, seq_len, emb_dim = in_shape

    def _bwd_map(local_dy):
      # local_dy: [mb_local, L // S, D] -> all_gather along 'stage' -> [S, mb_local, L // S, D]
      gathered = jax.lax.all_gather(local_dy[None, ...], "stage", axis=0, tiled=True)
      dy0 = jnp.reshape(
          jnp.transpose(gathered, (1, 0, 2, 3)),
          (local_dy.shape[0], seq_len, emb_dim),
      )
      stage_idx = jax.lax.axis_index("stage")
      dy_stage = jnp.where(stage_idx == 0, dy0, jnp.zeros_like(dy0))
      return dy_stage[None, ...]

    dy_by_stage = jax.shard_map(
        _bwd_map,
        mesh=mesh,
        in_specs=rows_spec,
        out_specs=P("stage", "fsdp", None, None),
        check_vma=False,
    )(dy_rows)
    return (dy_by_stage,)

  scatter_stage0_to_rows.defvjp(_fwd, _bwd)
  del stage_in_spec
  return scatter_stage0_to_rows


def _permute_batch_to_token_rows(arr: jax.Array, num_stages: int) -> jax.Array:
  """Permutes `[mb, L]` -> `[S * mb, L // S]` matching `scatter_stage0_to_rows`."""
  mb, seq_len = arr.shape
  return jnp.reshape(
      jnp.transpose(jnp.reshape(arr, (mb, num_stages, seq_len // num_stages)), (1, 0, 2)),
      (num_stages * mb, seq_len // num_stages),
  )


def _make_unequal_masks(rng: np.random.Generator, batch_size: int, seq_len: int, num_microbatches: int) -> np.ndarray:
  """Creates unequal non-pad token counts across microbatches, including an all-pad microbatch."""
  mb = batch_size // num_microbatches
  masks = np.zeros((batch_size, seq_len), dtype=np.int32)
  # Microbatch 0: mostly valid packed segments (1s and 2s).
  masks[0:mb, : seq_len - 1] = 1
  masks[0:mb, seq_len // 2 : seq_len - 1] = 2
  # Microbatch 1: all padding (0 valid tokens) — exercises global total_weights denominator!
  if num_microbatches >= 2:
    masks[mb : 2 * mb, :] = 0
  # Remaining microbatches: random sparse lengths.
  for m in range(2, num_microbatches):
    for b in range(m * mb, (m + 1) * mb):
      valid_len = int(rng.integers(1, seq_len + 1))
      masks[b, :valid_len] = 1
  return masks


class PipelineTailTest(unittest.TestCase):
  """Tests token-sharded PipelineTailHead numerical parity, decoder/train integration, and LB site counts."""

  def setUp(self):
    super().setUp()
    self.assertEqual(
        jax.device_count(),
        8,
        f"Expected 8 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=8), got {jax.device_count()}",
    )

  def test_token_sharded_tail_parity_untied_head(self):
    """Sum of per-microbatch token-sharded PipelineTailHead losses & grads == full-batch head + loss_fn."""
    num_stages = 4
    num_microbatches = 4
    cfg = _init_config(
        "model_name=default",
        "override_model_config=True",
        "decoder_block=simple",
        "base_emb_dim=32",
        "base_mlp_dim=64",
        "base_num_query_heads=2",
        "base_num_kv_heads=2",
        "head_dim=16",
        "base_num_decoder_layers=8",
        "vocab_size=96",
        f"ici_pipeline_parallelism={num_stages}",
        "ici_fsdp_parallelism=2",
        "num_layers_per_pipeline_stage=1",
        "num_pipeline_repeats=2",
        f"num_pipeline_microbatches={num_microbatches}",
        "per_device_batch_size=1",
        "max_target_length=16",
        "logits_via_embedding=False",
        "z_loss_multiplier=1e-4",
    )
    mesh = _make_mesh(cfg)
    batch_size = int(cfg.micro_batch_size_to_train_on)
    seq_len = int(cfg.max_target_length)
    emb_dim = int(cfg.emb_dim)
    mb_size = batch_size // num_microbatches

    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
      decoder = model.decoder

      rng = np.random.default_rng(42)
      y_np = rng.standard_normal((batch_size, seq_len, emb_dim)).astype(np.float32)
      targets_np = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)
      seg_np = _make_unequal_masks(rng, batch_size, seq_len, num_microbatches)

      y_full = jax.device_put(y_np, NamedSharding(mesh, P(("stage", "fsdp"), None, None)))
      targets_full = jax.device_put(targets_np, NamedSharding(mesh, P(None, None)))
      seg_full = jax.device_put(seg_np, NamedSharding(mesh, P(None, None)))

      tail_head = PipelineTailHead(
          config=cfg,
          mesh=mesh,
          decoder_norm=decoder.decoder_norm,
          dropout=decoder.dropout,
          logits_dense=decoder.logits_dense,
          shared_embedding=None,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          lm_head_axes=decoder.lm_head_axes,
      )
      head_graphdef, head_params, head_rest = nnx.split(tail_head, nnx.Param, ...)

      # Full-batch reference: apply_output_head + masked_token_xent_sums + global total_weights normalization.
      def full_batch_fn(params, y):
        merged_head = nnx.merge(head_graphdef, params, head_rest)
        logits = apply_output_head_fn(
            cfg,
            mesh,
            merged_head.decoder_norm,
            merged_head.dropout,
            merged_head.logits_dense,
            None,
            y,
            True,
            MODEL_MODE_TRAIN,
            lm_head_axes=decoder.lm_head_axes,
        )
        # Also verify NNXDecoder.apply_output_head refactor produces identical logits.
        logits_method = decoder.apply_output_head(
            model.token_embedder, y, deterministic=True, model_mode=MODEL_MODE_TRAIN
        )
        xent_sum, z_sum = masked_token_xent_sums(logits, targets_full, seg_full, cfg, mesh)
        total_weights = jnp.sum(seg_full != 0)
        loss = xent_sum / (total_weights + EPS)
        return loss, (xent_sum, z_sum / (total_weights + EPS), logits, logits_method)

      (ref_loss, (ref_xent, ref_z, ref_logits, ref_logits_method)), (ref_dparams, ref_dy) = jax.jit(
          jax.value_and_grad(full_batch_fn, argnums=(0, 1), has_aux=True)
      )(head_params, y_full)
      np.testing.assert_allclose(np.asarray(ref_logits), np.asarray(ref_logits_method), rtol=0, atol=0)

      # Token-sharded per-microbatch PipelineTailHead execution via stage-0 psum_scatter / all_gather.
      scatter_fn = _make_stage0_to_token_rows_fn(mesh, num_stages)

      def microbatch_tail_sum_fn(params, y):
        total_weights = jnp.sum(seg_full != 0)
        loss_scale = 1.0 / (total_weights + EPS)
        total_loss = jnp.asarray(0.0, jnp.float32)
        total_xent = jnp.asarray(0.0, jnp.float32)
        total_z = jnp.asarray(0.0, jnp.float32)

        for m in range(num_microbatches):
          y_m = y[m * mb_size : (m + 1) * mb_size]
          # Place microbatch m on stage 0 of [S, mb, L, D] sharded over ('stage', 'fsdp', None, None).
          stage_ids = jnp.arange(num_stages)[:, None, None, None]
          y_by_stage = jax.lax.with_sharding_constraint(
              jnp.where(stage_ids == 0, y_m[None, ...], 0.0),
              NamedSharding(mesh, P("stage", "fsdp", None, None)),
          )
          y_rows = scatter_fn(y_by_stage)
          batch_rows = {
              "targets": jax.lax.with_sharding_constraint(
                  _permute_batch_to_token_rows(targets_full[m * mb_size : (m + 1) * mb_size], num_stages),
                  NamedSharding(mesh, P(("stage", "fsdp"), None)),
              ),
              "targets_segmentation": jax.lax.with_sharding_constraint(
                  _permute_batch_to_token_rows(seg_full[m * mb_size : (m + 1) * mb_size], num_stages),
                  NamedSharding(mesh, P(("stage", "fsdp"), None)),
              ),
          }
          merged_head = nnx.merge(head_graphdef, params, head_rest)
          loss_m, metrics_m = merged_head(y_rows, batch_rows)
          total_loss = total_loss + loss_scale * loss_m
          total_xent = total_xent + metrics_m["xent_sum"]
          total_z = total_z + metrics_m["z_loss_sum"]

        return total_loss, (total_xent, total_z / (total_weights + EPS))

      (tail_loss, (tail_xent, tail_z)), (tail_dparams, tail_dy) = jax.jit(
          jax.value_and_grad(microbatch_tail_sum_fn, argnums=(0, 1), has_aux=True)
      )(head_params, y_full)

      np.testing.assert_allclose(float(tail_loss), float(ref_loss), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(tail_xent), float(ref_xent), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(tail_z), float(ref_z), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(tail_dy), np.asarray(ref_dy), rtol=1e-6, atol=1e-6)
      for (path, got), (_, exp) in zip(
          jax.tree_util.tree_leaves_with_path(tail_dparams),
          jax.tree_util.tree_leaves_with_path(ref_dparams),
      ):
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(exp),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"Param grad mismatch at {path}",
        )

  def test_token_sharded_tail_parity_tied_embedding_and_manual_ga(self):
    """Verifies tied `logits_via_embedding=True` (input lookup + head grad) and manual GA scaling."""
    for ga_steps in (1, 2):
      with self.subTest(gradient_accumulation_steps=ga_steps):
        num_stages = 2
        num_microbatches = 4
        cfg = _init_config(
            "model_name=default",
            "override_model_config=True",
            "decoder_block=simple",
            "base_emb_dim=32",
            "base_mlp_dim=64",
            "base_num_query_heads=2",
            "base_num_kv_heads=2",
            "head_dim=16",
            "base_num_decoder_layers=4",
            "vocab_size=80",
            f"ici_pipeline_parallelism={num_stages}",
            "ici_fsdp_parallelism=4",
            "num_layers_per_pipeline_stage=1",
            "num_pipeline_repeats=2",
            f"num_pipeline_microbatches={num_microbatches}",
            f"gradient_accumulation_steps={ga_steps}",
            "use_tunix_gradient_accumulation=False",
            "per_device_batch_size=2",
            "max_target_length=12",
            "logits_via_embedding=True",
            "normalize_embedding_logits=True",
            "final_logits_soft_cap=30.0",
            "z_loss_multiplier=5e-4",
        )
        mesh = _make_mesh(cfg)
        batch_size = int(cfg.micro_batch_size_to_train_on)
        seq_len = int(cfg.max_target_length)
        emb_dim = int(cfg.emb_dim)
        mb_size = batch_size // num_microbatches

        with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
          model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=7, dropout=8))
          decoder = model.decoder

          rng = np.random.default_rng(123 + ga_steps)
          inputs_np = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)
          targets_np = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)
          seg_np = _make_unequal_masks(rng, batch_size, seq_len, num_microbatches)
          proj_np = rng.standard_normal((emb_dim, emb_dim)).astype(np.float32) * 0.25

          inputs_arr = jax.device_put(inputs_np, NamedSharding(mesh, P(None, None)))
          targets_arr = jax.device_put(targets_np, NamedSharding(mesh, P(None, None)))
          seg_arr = jax.device_put(seg_np, NamedSharding(mesh, P(None, None)))
          proj_w = jax.device_put(proj_np, NamedSharding(mesh, P(None, None)))

          tail_head = PipelineTailHead(
              config=cfg,
              mesh=mesh,
              decoder_norm=decoder.decoder_norm,
              dropout=decoder.dropout,
              logits_dense=None,
              shared_embedding=model.token_embedder,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
              lm_head_axes=decoder.lm_head_axes,
          )
          head_graphdef, head_params, head_rest = nnx.split(tail_head, nnx.Param, ...)

          def full_batch_tied_fn(params, w_mid):
            merged_head = nnx.merge(head_graphdef, params, head_rest)
            tok_emb = merged_head.shared_embedding(inputs_arr, model_mode=MODEL_MODE_TRAIN)
            y = jnp.einsum("bld,df->blf", tok_emb, w_mid)
            logits = apply_output_head_fn(
                cfg,
                mesh,
                merged_head.decoder_norm,
                merged_head.dropout,
                None,
                merged_head.shared_embedding,
                y,
                True,
                MODEL_MODE_TRAIN,
                lm_head_axes=decoder.lm_head_axes,
            )
            xent_sum, _ = masked_token_xent_sums(logits, targets_arr, seg_arr, cfg, mesh)
            total_weights = jnp.sum(seg_arr != 0)
            loss = xent_sum if ga_steps > 1 else xent_sum / (total_weights + EPS)
            return loss

          def microbatch_tied_fn(params, w_mid):
            merged_head = nnx.merge(head_graphdef, params, head_rest)
            tok_emb = merged_head.shared_embedding(inputs_arr, model_mode=MODEL_MODE_TRAIN)
            y = jnp.einsum("bld,df->blf", tok_emb, w_mid)
            total_weights = jnp.sum(seg_arr != 0)
            loss_scale = 1.0 if ga_steps > 1 else 1.0 / (total_weights + EPS)
            total_loss = jnp.asarray(0.0, jnp.float32)
            for m in range(num_microbatches):
              y_m = y[m * mb_size : (m + 1) * mb_size]
              y_rows = jnp.reshape(
                  jnp.transpose(
                      jnp.reshape(y_m, (mb_size, num_stages, seq_len // num_stages, emb_dim)),
                      (1, 0, 2, 3),
                  ),
                  (num_stages * mb_size, seq_len // num_stages, emb_dim),
              )
              batch_rows = {
                  "targets": _permute_batch_to_token_rows(
                      targets_arr[m * mb_size : (m + 1) * mb_size], num_stages
                  ),
                  "targets_segmentation": _permute_batch_to_token_rows(
                      seg_arr[m * mb_size : (m + 1) * mb_size], num_stages
                  ),
              }
              loss_m, _ = merged_head(y_rows, batch_rows)
              total_loss = total_loss + loss_scale * loss_m
            return total_loss

          ref_loss, (ref_dparams, ref_dw) = jax.jit(
              jax.value_and_grad(full_batch_tied_fn, argnums=(0, 1))
          )(head_params, proj_w)
          tail_loss, (tail_dparams, tail_dw) = jax.jit(
              jax.value_and_grad(microbatch_tied_fn, argnums=(0, 1))
          )(head_params, proj_w)

          np.testing.assert_allclose(float(tail_loss), float(ref_loss), rtol=1e-6, atol=1e-6)
          np.testing.assert_allclose(np.asarray(tail_dw), np.asarray(ref_dw), rtol=1e-6, atol=1e-6)
          for (path, got), (_, exp) in zip(
              jax.tree_util.tree_leaves_with_path(tail_dparams),
              jax.tree_util.tree_leaves_with_path(ref_dparams),
          ):
            # `attend_on_embedding` casts `embedding_table` to bfloat16, so its VJP rounds each
            # microbatch's `d_embedding` to bfloat16 before summing across microbatches (~1-2 bf16 ULPs).
            is_tied_embed = any(getattr(k, "key", None) == "shared_embedding" for k in path)
            scale = float(np.max(np.abs(np.asarray(exp)))) + 1.0
            tol = (2e-2, 4e-3 * scale) if is_tied_embed else (1e-6, 1e-6)
            np.testing.assert_allclose(
                np.asarray(got),
                np.asarray(exp),
                rtol=tol[0],
                atol=tol[1],
                err_msg=f"Tied param grad mismatch at {path}",
            )

  def test_decoder_and_train_loss_fn_v_tail_and_moe_lb_loss_parity(self):
    """End-to-end Transformer + NNXDecoder + train.loss_fn V-tail path with MoE LB loss (no double count)."""
    num_stages = 2
    num_microbatches = 4
    cfg = _init_config(
        "model_name=default",
        "override_model_config=True",
        "decoder_block=qwen3_moe",
        "base_emb_dim=32",
        "base_mlp_dim=64",
        "base_moe_mlp_dim=64",
        "num_experts=4",
        "num_experts_per_tok=2",
        "load_balance_loss_weight=0.05",
        "sparse_matmul=False",
        "megablox=False",
        "base_num_query_heads=2",
        "base_num_kv_heads=2",
        "head_dim=16",
        "base_num_decoder_layers=4",
        "vocab_size=64",
        f"ici_pipeline_parallelism={num_stages}",
        "ici_fsdp_parallelism=4",
        "num_layers_per_pipeline_stage=1",
        "num_pipeline_repeats=2",
        f"num_pipeline_microbatches={num_microbatches}",
        "per_device_batch_size=2",
        "eval_per_device_batch_size=2",
        "max_target_length=8",
        "logits_via_embedding=False",
        "z_loss_multiplier=2e-4",
    )
    mesh = _make_mesh(cfg)
    batch_size = int(cfg.micro_batch_size_to_train_on)
    seq_len = int(cfg.max_target_length)
    mb_size = batch_size // num_microbatches
    num_layers = int(cfg.num_decoder_layers)
    self.assertEqual(num_moe_lb_loss_sites(cfg), num_layers)

    class _MockVPipeline(nnx.Module):
      """Minimal pipeline module exercising NNXDecoder's exact PipelineTail + stop-grad LB contract."""

      def __init__(self, emb_dim: int, n_layers: int):
        self.stage_scale = nnx.Param(jnp.linspace(0.9, 1.1, emb_dim, dtype=jnp.float32))
        self.router_param = nnx.Param(jnp.linspace(0.2, 0.8, n_layers, dtype=jnp.float32))

      def get_weight_sharding(self):
        return None

      def _lb_per_microbatch(self, x_mb: jax.Array) -> jax.Array:
        # Differentiable per-layer LB vector [n_layers] depending on both router_param and x_mb.
        act_term = jnp.mean(jnp.square(x_mb))
        return cfg.load_balance_loss_weight * (jnp.square(self.router_param[...]) + 0.1 * act_term)

      def __call__(
          self,
          inputs: jax.Array,
          segment_ids,
          positions,
          deterministic: bool,
          model_mode: str,
          logical_partition_spec=None,
          tail: PipelineTail | None = None,
      ):
        del segment_ids, positions, deterministic, model_mode, logical_partition_spec
        if tail is None:
          # Standard / reference path: sow live moe_lb_loss averaged over microbatches.
          lb_mbs = []
          outs = []
          for m in range(num_microbatches):
            x_m = inputs[m * mb_size : (m + 1) * mb_size]
            outs.append(x_m * self.stage_scale[...])
            lb_mbs.append(self._lb_per_microbatch(x_m))
          lb_mean_over_mb = jnp.mean(jnp.stack(lb_mbs, axis=0), axis=0)
          self.sow(nnx.Intermediate, "moe_lb_loss", lb_mean_over_mb)
          return jnp.concatenate(outs, axis=0)

        # V-schedule tail path: sow stop_gradient(moe_lb_loss) for scalar reporting, and
        # differentiate each microbatch's (loss_scale * tail_loss + lb_loss_scale * sum_layers(lb_m)).
        total_loss = jnp.asarray(0.0, jnp.float32)
        total_xent = jnp.asarray(0.0, jnp.float32)
        total_z = jnp.asarray(0.0, jnp.float32)
        lb_mbs = []
        emb_dim = inputs.shape[-1]
        for m in range(num_microbatches):
          x_m = inputs[m * mb_size : (m + 1) * mb_size]
          y_m = x_m * self.stage_scale[...]
          lb_m = self._lb_per_microbatch(x_m)
          lb_mbs.append(jax.lax.stop_gradient(lb_m))
          y_rows = jnp.reshape(
              jnp.transpose(
                  jnp.reshape(y_m, (mb_size, num_stages, seq_len // num_stages, emb_dim)),
                  (1, 0, 2, 3),
              ),
              (num_stages * mb_size, seq_len // num_stages, emb_dim),
          )
          batch_rows = {
              "targets": _permute_batch_to_token_rows(
                  tail.batch["targets"][m * mb_size : (m + 1) * mb_size], num_stages
              ),
              "targets_segmentation": _permute_batch_to_token_rows(
                  tail.batch["targets_segmentation"][m * mb_size : (m + 1) * mb_size], num_stages
              ),
          }
          loss_m, metrics_m = tail.module(y_rows, batch_rows)
          # Inject exact lb_loss_scale cotangent with zero primal contribution (value comes from sown stop-grad LB).
          lb_grad_term = tail.lb_loss_scale * jnp.sum(lb_m - jax.lax.stop_gradient(lb_m))
          total_loss = total_loss + tail.loss_scale * loss_m + lb_grad_term
          total_xent = total_xent + metrics_m["xent_sum"]
          total_z = total_z + metrics_m["z_loss_sum"]

        self.sow(nnx.Intermediate, "moe_lb_loss", jnp.mean(jnp.stack(lb_mbs, axis=0), axis=0))
        return total_loss, {"xent_sum": total_xent, "z_loss_sum": total_z}

    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      model_ref = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=11, dropout=12))
      model_ref.decoder.pipeline_module = _MockVPipeline(cfg.emb_dim, num_layers)
      gdef, params_init, rest_init = nnx.split(model_ref, nnx.Param, ...)

      rng = np.random.default_rng(99)
      data = {
          "inputs": jnp.asarray(rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)),
          "inputs_position": jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len)),
          "inputs_segmentation": jnp.ones((batch_size, seq_len), dtype=jnp.int32),
          "targets": jnp.asarray(rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)),
          "targets_segmentation": jnp.asarray(_make_unequal_masks(rng, batch_size, seq_len, num_microbatches)),
      }

      def run_step(params, cfg_obj, is_train=True):
        m = nnx.merge(gdef, params, rest_init, copy=True)
        m.config = cfg_obj
        m.decoder.config = cfg_obj
        return train.loss_fn(m, cfg_obj, dict(data), None, None, is_train=is_train)

      # Reference path: pipeline_schedule = "gpipe"
      (ref_loss, ref_aux), ref_grads = jax.jit(
          jax.value_and_grad(lambda p: run_step(p, cfg, is_train=True), has_aux=True)
      )(params_init)

      class _CfgOverlay:
        """Thin read-only config overlay delegating all HyperParameters attributes to `base`."""

        def __init__(self, base, **overrides):
          object.__setattr__(self, "_base", base)
          object.__setattr__(self, "_overrides", overrides)

        def __getattr__(self, name):
          overrides = object.__getattribute__(self, "_overrides")
          if name in overrides:
            return overrides[name]
          return getattr(object.__getattribute__(self, "_base"), name)

        def __hash__(self):
          overrides = object.__getattribute__(self, "_overrides")
          return hash((id(object.__getattribute__(self, "_base")), tuple(sorted(overrides.items()))))

      # V-schedule path: pipeline_schedule = "zb_v"
      cfg_v = _CfgOverlay(cfg, pipeline_schedule="zb_v")
      (v_loss, v_aux), v_grads = jax.jit(
          jax.value_and_grad(lambda p: run_step(p, cfg_v, is_train=True), has_aux=True)
      )(params_init)

      np.testing.assert_allclose(float(v_loss), float(ref_loss), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(v_aux["xent_sum"]), float(ref_aux["xent_sum"]), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(v_aux["z_loss"]), float(ref_aux["z_loss"]), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(v_aux["moe_lb_loss"]), float(ref_aux["moe_lb_loss"]), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(int(v_aux["total_weights"]), int(ref_aux["total_weights"]))

      for (path, got), (_, exp) in zip(
          jax.tree_util.tree_leaves_with_path(v_grads),
          jax.tree_util.tree_leaves_with_path(ref_grads),
      ):
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(exp),
            rtol=1e-6,
            atol=1e-6,
            err_msg=f"End-to-end V-tail grad mismatch at {path}",
        )

      # Also verify eval mode (is_train=False, mtp_eval_target_module > 0 guard on logits=None).
      cfg_v_eval = _CfgOverlay(cfg, pipeline_schedule="zb_v", mtp_eval_target_module=1)
      eval_loss, eval_aux = jax.jit(lambda p: run_step(p, cfg_v_eval, is_train=False))(params_init)
      np.testing.assert_allclose(float(eval_loss), float(ref_loss), rtol=1e-6, atol=1e-6)
      self.assertNotIn("logits", eval_aux["intermediate_outputs"])

  def test_num_moe_lb_loss_sites_matches_non_pp_tiny_models(self):
    """`num_moe_lb_loss_sites(config)` equals exact length of concatenated `moe_lb_loss` on non-PP tiny models."""
    cases = [
        (
            "deepseek_mixed_dense_and_moe",
            [
                "model_name=deepseek3-tiny",
                "override_model_config=True",
                "base_num_decoder_layers=4",
                "first_num_dense_layers=1",
                "vocab_size=128",
                "num_experts=4",
                "num_experts_per_tok=2",
                "load_balance_loss_weight=0.01",
                "sparse_matmul=False",
                "megablox=False",
                "per_device_batch_size=1",
                "max_target_length=8",
            ],
            3,
        ),
        (
            "deepseek_all_moe",
            [
                "model_name=deepseek3-tiny",
                "override_model_config=True",
                "base_num_decoder_layers=4",
                "first_num_dense_layers=0",
                "base_mlp_dim=64",
                "base_moe_mlp_dim=64",
                "vocab_size=128",
                "num_experts=4",
                "num_experts_per_tok=2",
                "load_balance_loss_weight=0.01",
                "sparse_matmul=False",
                "megablox=False",
                "per_device_batch_size=1",
                "max_target_length=8",
            ],
            4,
        ),
        (
            "qwen3_moe_tiny",
            [
                "model_name=default",
                "override_model_config=True",
                "decoder_block=qwen3_moe",
                "base_emb_dim=32",
                "base_mlp_dim=64",
                "base_moe_mlp_dim=64",
                "base_num_query_heads=2",
                "base_num_kv_heads=2",
                "head_dim=16",
                "base_num_decoder_layers=3",
                "vocab_size=128",
                "num_experts=4",
                "num_experts_per_tok=2",
                "load_balance_loss_weight=0.01",
                "sparse_matmul=False",
                "megablox=False",
                "per_device_batch_size=1",
                "max_target_length=8",
            ],
            3,
        ),
        (
            "mixtral_tiny",
            [
                "model_name=default",
                "override_model_config=True",
                "decoder_block=mixtral",
                "base_emb_dim=32",
                "base_mlp_dim=64",
                "base_moe_mlp_dim=64",
                "base_num_query_heads=2",
                "base_num_kv_heads=2",
                "head_dim=16",
                "base_num_decoder_layers=2",
                "vocab_size=128",
                "num_experts=4",
                "num_experts_per_tok=2",
                "load_balance_loss_weight=0.01",
                "sparse_matmul=False",
                "megablox=False",
                "per_device_batch_size=1",
                "max_target_length=8",
            ],
            2,
        ),
    ]

    for name, extra_args, expected_sites in cases:
      with self.subTest(model_case=name):
        cfg = _init_config(*extra_args)
        self.assertEqual(num_moe_lb_loss_sites(cfg), expected_sites)

        mesh = _make_mesh(cfg)
        batch_size = int(cfg.micro_batch_size_to_train_on)
        seq_len = int(cfg.max_target_length)
        with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
          model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
          inputs = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
          positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
          seg_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
          _ = model(
              decoder_input_tokens=inputs,
              decoder_positions=positions,
              decoder_segment_ids=seg_ids,
              enable_dropout=False,
          )
          intermediates = nnx.pop(model, nnx.Intermediate).to_pure_dict()
          moe_lb_losses = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_lb_loss")
          self.assertTrue(moe_lb_losses, f"Expected non-empty moe_lb_loss for {name}")
          concat_lb = jnp.concatenate(moe_lb_losses)
          self.assertEqual(concat_lb.shape, (num_moe_lb_loss_sites(cfg),))

  def test_num_moe_lb_loss_sites_architecture_formulas(self):
    """Verifies closed-form `num_moe_lb_loss_sites` across additional MoE and dense decoder block types."""
    self.assertEqual(
        num_moe_lb_loss_sites(
            types.SimpleNamespace(
                decoder_block=DecoderBlockType.DEEPSEEK4,
                num_decoder_layers=10,
                first_num_hash_layers=2,
                num_experts=16,
            )
        ),
        8,
    )
    self.assertEqual(
        num_moe_lb_loss_sites(
            types.SimpleNamespace(
                decoder_block=DecoderBlockType.QWEN3_5,
                num_decoder_layers=6,
                num_experts=8,
            )
        ),
        6,
    )
    self.assertEqual(
        num_moe_lb_loss_sites(
            types.SimpleNamespace(
                decoder_block=DecoderBlockType.QWEN3_5,
                num_decoder_layers=6,
                num_experts=1,
            )
        ),
        0,
    )
    self.assertEqual(
        num_moe_lb_loss_sites(
            types.SimpleNamespace(
                decoder_block=DecoderBlockType.LLAMA4,
                num_decoder_layers=8,
                interleave_moe_layer_step=2,
                num_experts=16,
            )
        ),
        4,
    )
    self.assertEqual(
        num_moe_lb_loss_sites(
            types.SimpleNamespace(
                decoder_block=DecoderBlockType.SIMPLE,
                num_decoder_layers=8,
                num_experts=1,
            )
        ),
        0,
    )

  def test_apply_moe_bias_updates_by_path_populates_step_diagnostics(self):
    """Verifies PP `_apply_moe_bias_updates_by_path` records `diag_bias_values` and `diag_bias_updates`."""

    class GateLogit(nnx.Module):

      def __init__(self):
        self.bias = nnx.Variable(jnp.zeros((2, 2, 4), dtype=jnp.float32))

    class StageHolder(nnx.Module):

      def __init__(self):
        self.gate = GateLogit()

    class MockDecoder(nnx.Module):

      def __init__(self):
        self.pipeline_module = StageHolder()

    dec = MockDecoder()
    counts = jnp.array(
        [[[10.0, 2.0, 2.0, 2.0], [1.0, 9.0, 3.0, 3.0]], [[4.0, 4.0, 8.0, 0.0], [2.0, 2.0, 2.0, 10.0]]],
        dtype=jnp.float32,
    )
    intermediates = {"pipeline_module": {"moe_bias_updates": (counts,)}}
    cfg = types.SimpleNamespace(using_pipeline_parallelism=True, routed_bias_update_rate=1e-3)
    diag_vals = []
    diag_updates = []
    train._apply_moe_bias_updates_by_path(  # pylint: disable=protected-access
        dec,
        intermediates,
        cfg,
        diag_bias_values=diag_vals,
        diag_bias_updates=diag_updates,
    )
    self.assertEqual(len(diag_vals), 1)
    self.assertEqual(len(diag_updates), 1)
    diag = train.step_diagnostics({"w": jnp.ones((4,), dtype=jnp.float32)}, False, diag_vals, diag_updates)
    self.assertGreater(float(diag["diag/moe_bias_update_nonzero"]), 0.0)


if __name__ == "__main__":
  unittest.main()
