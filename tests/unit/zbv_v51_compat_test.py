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

"""Unit tests for v5.1 full-model pipeline compatibility: L>1 remat, TP>1 tape sharding, and masked tail layers."""

import contextlib
import sys
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import optax
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import normalizations
from maxtext.layers import pipeline_tail
from maxtext.layers import quantizations
from maxtext.layers import v_pipeline
from maxtext.layers import zbv_ops
from maxtext.models import models
from maxtext.trainers.pre_train import train as train_lib
from maxtext.utils import maxtext_utils
from maxtext.utils import pipeline_utils
from tests.utils.test_helpers import get_test_config_path

ALL_SCHEDULES = ("gpipe", "1f1b_v", "zb_v", "dualpipe_v")
V_SCHEDULES = ("1f1b_v", "zb_v", "dualpipe_v")


def _cpu_ragged_all_to_all(  # pylint: disable=too-many-positional-arguments
    operand,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    *,
    axis_name,
    axis_index_groups=None,
):
  """CPU collective lowering for `ragged_all_to_all_p` preserving `output` in unwritten rows."""
  del send_sizes
  all_operands = jax.lax.all_gather(operand, axis_name=axis_name, axis_index_groups=axis_index_groups)
  output_offsets_ = jax.lax.all_to_all(
      output_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  input_offsets_ = jax.lax.all_to_all(
      input_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  num_slices = int(recv_sizes.shape[0])
  num_devices = int(all_operands.shape[0])
  slices_per_device = num_slices // num_devices
  rows = jnp.arange(output.shape[0], dtype=output_offsets_.dtype)
  result = output
  for i in range(num_slices):
    src_idx = i // slices_per_device
    out_start = output_offsets_[i]
    size = recv_sizes[i]
    in_start = input_offsets_[i]
    in_slice = (rows >= out_start) & (rows < out_start + size)
    src_rows = jnp.clip(in_start + (rows - out_start), 0, operand.shape[0] - 1)
    gathered = all_operands[src_idx, src_rows]
    mask = jnp.expand_dims(in_slice, tuple(range(1, output.ndim)))
    result = jnp.where(mask, gathered, result)
  return result


mlir.register_lowering(
    jax.lax.ragged_all_to_all_p,
    mlir.lower_fun(_cpu_ragged_all_to_all, multiple_results=False),
    platform="cpu",
)


@contextlib.contextmanager
def _use_4_devices():
  """Restricts visible JAX devices to 4 devices."""
  real_devices = list(jax.devices())
  if len(real_devices) < 4:
    pytest.skip(f"Requires >= 4 devices, found {len(real_devices)}")
  if len(real_devices) == 4:
    yield real_devices
    return
  subset = real_devices[:4]
  with (
      mock.patch.object(jax, "devices", side_effect=lambda *a, **kw: subset),
      mock.patch.object(jax, "local_devices", side_effect=lambda *a, **kw: subset),
      mock.patch.object(jax, "device_count", side_effect=lambda *a, **kw: 4),
      mock.patch.object(jax, "local_device_count", side_effect=lambda *a, **kw: 4),
  ):
    yield subset


def _chunk_to_slot(schedule: str, num_stages: int, chunk_idx: int) -> tuple[int, int]:
  """Maps sequential chunk index `0 .. 2*S - 1` to `(row, stage)` in `(2, S)` storage."""
  if schedule in V_SCHEDULES:
    idx_2d = np.asarray(pipeline_utils.v_storage_layer_indices(num_stages))
    matches = np.argwhere(idx_2d == chunk_idx)
    assert matches.shape == (1, 2), f"Expected unique match for chunk {chunk_idx}, got {matches}"
    return int(matches[0, 0]), int(matches[0, 1])
  return chunk_idx // num_stages, chunk_idx % num_stages


def _make_cfg(*, run_name: str, decoder_block: str = "llama2", **overrides):
  hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
  kwargs = dict(  # pylint: disable=use-dict-literal
      run_name=run_name,
      hardware=hardware,
      skip_jax_distributed_system=True,
      dataset_type="synthetic",
      enable_checkpointing=False,
      enable_goodput_recording=False,
      log_config=False,
      decoder_block=decoder_block,
      dtype="float32",
      weight_dtype="float32",
      matmul_precision="highest",
      attention="dot_product",
      base_emb_dim=64,
      base_mlp_dim=128,
      base_moe_mlp_dim=128,
      base_num_query_heads=4,
      base_num_kv_heads=2 if decoder_block == "qwen3_moe" else 4,
      head_dim=16,
      vocab_size=64,
      normalization_layer_epsilon=1e-6,
      max_target_length=16,
      per_device_batch_size=2.0,
      eval_per_device_batch_size=2.0,
      allow_split_physical_axes=True,
      scan_layers=False,
      scan_layers_per_stage=False,
      set_remat_policy_on_pipeline_iterations=True,
      remat_policy="full",
      pipeline_fsdp_ag_once=True,
      pipeline_fsdp_ag_per_repeat=False,
      pipeline_delay_activation_forwarding=False,
      enable_dropout=False,
      dropout_rate=0.0,
      logits_via_embedding=False,
      z_loss_multiplier=1e-4,
      mtp_num_layers=0,
  )
  if decoder_block == "qwen3_moe":
    kwargs.update(
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        use_ring_of_experts=False,
        capacity_factor=-1.0,
        load_balance_loss_weight=0.01,
    )
  kwargs.update(overrides)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


def _build_transformer(cfg):
  devices_array = maxtext_utils.create_device_mesh(cfg)
  mesh = Mesh(devices_array, cfg.mesh_axes)
  quant = quantizations.configure_quantization(cfg)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    model = models.Transformer(
        cfg, mesh, quant=quant, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=11)
    )
  return model, mesh


def _raw_param_dict(module: nnx.Module) -> dict:
  _, params_state, _ = nnx.split(module, nnx.Param, ...)
  return jax.tree.map(
      lambda arr: np.asarray(jax.device_get(arr)),
      nnx.to_pure_dict(params_state),
  )


def _set_module_params_from_np(module: nnx.Module, np_dict: dict, mesh: Mesh) -> None:
  _, params_state, _ = nnx.split(module, nnx.Param, ...)
  flat_state = nnx.to_flat_state(params_state)
  updated_items = []
  for path, var in flat_state:
    cur = np_dict
    for p in path:
      key = getattr(p, "key", p)
      cur = cur[key]
    old_val = var.get_value()
    shd = getattr(old_val, "sharding", None)
    arr = jnp.asarray(cur, dtype=old_val.dtype)
    if isinstance(shd, NamedSharding):
      arr = jax.device_put(arr, shd)
    updated_items.append((path, var.replace(value=arr)))
  nnx.update(module, nnx.from_flat_state(updated_items))


def _copy_pp1_weights_to_pp(
    ref_model: nnx.Module,
    pp_model: nnx.Module,
    pp_mesh: Mesh,
    *,
    schedule: str,
    num_stages: int,
    num_repeats: int,
    layers_per_stage: int,
    real_pp_layers: int | None = None,
    pre_pp_layers: int = 0,
) -> list[tuple[int, int, int, int]]:
  """Copies `PP=1` sequential weights into `pp_model` and returns `[(seq_idx, row, s, sub_i), ...]` for active PP layers."""
  ref_np = _raw_param_dict(ref_model)
  pp_np = _raw_param_dict(pp_model)

  pp_np["token_embedder"] = ref_np["token_embedder"]
  pp_np["decoder"]["decoder_norm"] = ref_np["decoder"]["decoder_norm"]
  if "logits_dense" in ref_np["decoder"]:
    pp_np["decoder"]["logits_dense"] = ref_np["decoder"]["logits_dense"]

  # Copy any pre-pipeline outside layers (`0 .. pre_pp_layers - 1`).
  if pre_pp_layers > 0:
    if "layers_outside_pipeline" in pp_np["decoder"]:
      # Scanned pre-pipeline layers stacked on param_scan_axis=0.
      stacked_pre = jax.tree.map(
          lambda *xs: np.stack(xs, axis=0),
          *(ref_np["decoder"][f"layers_{i}"] for i in range(pre_pp_layers)),
      )
      pp_np["decoder"]["layers_outside_pipeline"] = stacked_pre
    else:
      for i in range(pre_pp_layers):
        pp_np["decoder"][f"layers_outside_pipeline_{i}"] = ref_np["decoder"][f"layers_{i}"]

  num_chunks = num_repeats * num_stages
  total_slots = num_chunks * layers_per_stage
  eff_pp = total_slots if real_pp_layers is None else real_pp_layers
  n_inactive = total_slots - eff_pp
  assert 0 <= n_inactive < num_chunks

  # Seed inactive slots with large deterministic non-zero values so any leak is caught immediately.
  noise_rng = np.random.default_rng(777)
  pipe_layers_np = pp_np["decoder"]["pipeline_module"]["layers"]
  single_sublayer_mode = layers_per_stage == 1 and "layers_0" not in pipe_layers_np

  active_map: list[tuple[int, int, int, int]] = []
  seq_cursor = pre_pp_layers
  for c in range(num_chunks):
    row, s = _chunk_to_slot(schedule, num_stages, c)
    for sub_i in range(layers_per_stage):
      is_inactive = c >= (num_chunks - n_inactive) and sub_i == layers_per_stage - 1
      target_tree = pipe_layers_np if single_sublayer_mode else pipe_layers_np[f"layers_{sub_i}"]
      if is_inactive:
        def _put_noise(dst_arr, r=row, st=s):
          out = dst_arr.copy()
          out[r, st] = (noise_rng.standard_normal(out[r, st].shape) * 0.5).astype(out.dtype)
          return out
        updated = jax.tree.map(_put_noise, target_tree)
      else:
        src_tree = ref_np["decoder"][f"layers_{seq_cursor}"]
        def _put_real(dst_arr, src_arr, r=row, st=s):
          out = dst_arr.copy()
          out[r, st] = src_arr.astype(out.dtype)
          return out
        updated = jax.tree.map(_put_real, target_tree, src_tree)
        active_map.append((seq_cursor, row, s, sub_i))
        seq_cursor += 1
      if single_sublayer_mode:
        pp_np["decoder"]["pipeline_module"]["layers"] = updated
        pipe_layers_np = updated
      else:
        pipe_layers_np[f"layers_{sub_i}"] = updated

  _set_module_params_from_np(pp_model, pp_np, pp_mesh)
  return active_map


def _make_synthetic_batches(num_steps: int, batch_size: int, seq_len: int, vocab_size: int) -> list[dict[str, np.ndarray]]:
  rng = np.random.default_rng(12345)
  batches = []
  for _ in range(num_steps):
    inputs = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int32)
    targets = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int32)
    seg = np.ones((batch_size, seq_len), dtype=np.int32)
    seg[:, -2:] = 0
    pos = np.broadcast_to(np.arange(seq_len, dtype=np.int32), (batch_size, seq_len)).copy()
    batches.append(
        {
            "inputs": inputs,
            "inputs_position": pos,
            "inputs_segmentation": seg,
            "targets": targets,
            "targets_position": pos,
            "targets_segmentation": seg,
        }
    )
  return batches


def _run_step0_grads_and_5step_losses(model: nnx.Module, cfg, mesh: Mesh, batches_np: list[dict[str, np.ndarray]]):
  """Computes Step-0 `(loss, dx_embed, param_grads_np)` and 5-step `optax.adamw` training losses."""
  tx = optax.adamw(learning_rate=3e-3, weight_decay=1e-2)

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    # 1. Compute explicit dx wrt post-embedding activation AND dw wrt all nnx.Param leaves on Step 0.
    b0 = {k: jnp.asarray(v) for k, v in batches_np[0].items()}
    graphdef, params_0, rest_0 = nnx.split(model, nnx.Param, ...)

    b_sz, s_len = batches_np[0]["inputs"].shape
    zero_delta = jnp.zeros((b_sz, s_len, cfg.emb_dim), dtype=jnp.float32)
    opt_state = tx.init(params_0)

    @jax.jit
    def _opt_step_with_dx(p_st, o_st, r_st, z_d, batch):
      def _l_fn(p_inner, dx_delta):
        m = nnx.merge(graphdef, p_inner, r_st, copy=True)
        orig_embed_call = m.token_embedder.__call__

        def _hooked_embed(*a, **kw):
          return orig_embed_call(*a, **kw) + dx_delta

        m.token_embedder.__call__ = _hooked_embed  # type: ignore[method-assign]
        l_v, _ = train_lib.loss_fn(m, cfg, batch, None, None, is_train=True)
        _, _, next_r = nnx.split(m, nnx.Param, ...)
        return l_v, next_r

      (l_val, next_r_st), (g_st, dx_val) = jax.value_and_grad(_l_fn, argnums=(0, 1), has_aux=True)(p_st, z_d)
      updates, new_o_st = tx.update(g_st, o_st, p_st)
      new_p_st = optax.apply_updates(p_st, updates)
      return new_p_st, new_o_st, next_r_st, l_val, g_st, dx_val

    losses = []
    dx_0_np = None
    grads_0_np = None
    cur_p, cur_o, cur_r = params_0, opt_state, rest_0
    for step_idx, b_np in enumerate(batches_np):
      b_jnp = {k: jnp.asarray(v) for k, v in b_np.items()}
      cur_p, cur_o, cur_r, l_step, g_step, dx_step = _opt_step_with_dx(cur_p, cur_o, cur_r, zero_delta, b_jnp)
      losses.append(float(jax.device_get(l_step)))
      if step_idx == 0:
        dx_0_np = np.asarray(jax.device_get(dx_step))
        grads_0_np = jax.tree.map(lambda arr: np.asarray(jax.device_get(arr)), nnx.to_pure_dict(g_step))
    step0_loss = losses[0]

  return float(jax.device_get(step0_loss)), dx_0_np, grads_0_np, losses


class ZbvV51CompatTest(unittest.TestCase):
  """Verifies PP=1 numerical parity (dx, dw, 5-step losses) and invariants for v5.1 compatibility fixes."""

  def test_gpt_oss_mlp_in_routed_moe_module_names(self):
    self.assertIn("GptOssMlp", pipeline_utils.ROUTED_MOE_MODULE_NAMES)
    self.assertTrue(pipeline_utils.is_routed_moe_path(("layers_0", "GptOssMlp", "wi_0")))

  def test_multi_layer_per_stage_l3_pp1_parity_dense_and_moe(self):
    """(a) Verifies L=3 layers/stage exact PP=1 parity (dx, dw, 5-step losses) for dense and MoE across all schedules."""
    with _use_4_devices():
      batches = _make_synthetic_batches(num_steps=5, batch_size=8, seq_len=16, vocab_size=64)
      for decoder_block in ("llama2", "qwen3_moe"):
        ref_extra = (
            {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 2}
            if decoder_block == "qwen3_moe"
            else {"ici_fsdp_parallelism": 4}
        )
        ref_cfg = _make_cfg(
            run_name=f"ref_l3_{decoder_block}",
            decoder_block=decoder_block,
            base_num_decoder_layers=12,
            ici_pipeline_parallelism=1,
            **ref_extra,
        )
        ref_model, ref_mesh = _build_transformer(ref_cfg)
        _, ref_dx, ref_dw, ref_losses = _run_step0_grads_and_5step_losses(ref_model, ref_cfg, ref_mesh, batches)

        pp_extra = (
            {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 1}
            if decoder_block == "qwen3_moe"
            else {"ici_fsdp_parallelism": 2}
        )
        for sched in ALL_SCHEDULES:
          with self.subTest(decoder_block=decoder_block, schedule=sched):
            pp_cfg = _make_cfg(
                run_name=f"pp_l3_{decoder_block}_{sched}",
                decoder_block=decoder_block,
                pipeline_schedule=sched,
                base_num_decoder_layers=12,
                ici_pipeline_parallelism=2,
                num_pipeline_repeats=2,
                num_layers_per_pipeline_stage=3,
                num_pipeline_microbatches=4,
                **pp_extra,
            )
            pp_model, pp_mesh = _build_transformer(pp_cfg)
            active_map = _copy_pp1_weights_to_pp(
                ref_model,
                pp_model,
                pp_mesh,
                schedule=sched,
                num_stages=2,
                num_repeats=2,
                layers_per_stage=3,
            )
            _, pp_dx, pp_dw, pp_losses = _run_step0_grads_and_5step_losses(pp_model, pp_cfg, pp_mesh, batches)

            np.testing.assert_allclose(pp_dx, ref_dx, rtol=2e-4, atol=2e-4)
            np.testing.assert_allclose(
                pp_dw["decoder"]["logits_dense"]["kernel"],
                ref_dw["decoder"]["logits_dense"]["kernel"],
                rtol=2e-4,
                atol=2e-4,
            )
            pipe_dw = pp_dw["decoder"]["pipeline_module"]["layers"]
            for seq_idx, row, s, sub_i in active_map:
              sub_dw = jax.tree.map(lambda arr, r=row, st=s: arr[r, st], pipe_dw[f"layers_{sub_i}"])
              ref_layer_dw = ref_dw["decoder"][f"layers_{seq_idx}"]
              for (k_path, g_pp), (_, g_ref) in zip(
                  jax.tree_util.tree_leaves_with_path(sub_dw),
                  jax.tree_util.tree_leaves_with_path(ref_layer_dw),
                  strict=True,
              ):
                np.testing.assert_allclose(
                    g_pp, g_ref, rtol=3e-4, atol=3e-4, err_msg=f"{decoder_block}/{sched} layer {seq_idx} {k_path}"
                )
            np.testing.assert_allclose(pp_losses, ref_losses, rtol=3e-4, atol=3e-4)

  def test_tp2_dense_cotangent_tape_sharding_and_shard_local_w_guard(self):
    """(b) Verifies TP=2 sharded cotangent tape specs, shard_local_w guard, and exact PP=1 parity across 5 steps."""
    with _use_4_devices():
      batches = _make_synthetic_batches(num_steps=5, batch_size=8, seq_len=16, vocab_size=64)
      ref_cfg = _make_cfg(
          run_name="ref_tp2",
          decoder_block="llama2",
          base_num_decoder_layers=8,
          ici_pipeline_parallelism=1,
          ici_tensor_parallelism=2,
          ici_fsdp_parallelism=2,
      )
      ref_model, ref_mesh = _build_transformer(ref_cfg)
      _, ref_dx, ref_dw, ref_losses = _run_step0_grads_and_5step_losses(ref_model, ref_cfg, ref_mesh, batches)

      # Verify _DENSE_RECORD_CTX + _infer_auto_dot_specs shards DenseGeneral tape entries over tensor.
      probe_cfg = _make_cfg(
          run_name="probe_tp2",
          decoder_block="llama2",
          pipeline_schedule="dualpipe_v",
          base_num_decoder_layers=8,
          ici_pipeline_parallelism=2,
          ici_tensor_parallelism=2,
          ici_fsdp_parallelism=1,
          num_pipeline_repeats=2,
          num_layers_per_pipeline_stage=2,
          num_pipeline_microbatches=4,
      )
      probe_devs = maxtext_utils.create_device_mesh(probe_cfg)
      probe_mesh = Mesh(probe_devs, probe_cfg.mesh_axes)
      with jax.set_mesh(probe_mesh), nn_partitioning.axis_rules(probe_cfg.logical_axis_rules):
        dense_tp = linears.DenseGeneral(
            in_features_shape=64,
            out_features_shape=128,
            kernel_axes=("embed", "mlp"),
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            rngs=nnx.Rngs(params=0),
        )
        dummy_x = jnp.zeros((2, 16, 64), dtype=jnp.float32)
        with zbv_ops.record_scope(mesh=probe_mesh) as recs:
          jax.eval_shape(lambda x: dense_tp(x), dummy_x)
        self.assertEqual(len(recs), 1)
        lhs_sp, dy_sp = recs[0].spec
        self.assertIn("tensor", tuple(dy_sp))
        self.assertIsNotNone(lhs_sp)

      # Verify PP=1 parity across gpipe, 1f1b_v, zb_v, and dualpipe_v (both shard_local_w=auto and false).
      for sched in ALL_SCHEDULES:
        slw_modes = ("auto", "false") if sched in ("zb_v", "dualpipe_v") else ("auto",)
        for slw_mode in slw_modes:
          with self.subTest(schedule=sched, shard_local_w=slw_mode):
            pp_cfg = _make_cfg(
                run_name=f"pp_tp2_{sched}_{slw_mode}",
                decoder_block="llama2",
                pipeline_schedule=sched,
                pipeline_zbv_shard_local_w=slw_mode,
                base_num_decoder_layers=8,
                ici_pipeline_parallelism=2,
                ici_tensor_parallelism=2,
                ici_fsdp_parallelism=1,
                num_pipeline_repeats=2,
                num_layers_per_pipeline_stage=2,
                num_pipeline_microbatches=4,
            )
            pp_model, pp_mesh = _build_transformer(pp_cfg)
            active_map = _copy_pp1_weights_to_pp(
                ref_model,
                pp_model,
                pp_mesh,
                schedule=sched,
                num_stages=2,
                num_repeats=2,
                layers_per_stage=2,
            )
            _, pp_dx, pp_dw, pp_losses = _run_step0_grads_and_5step_losses(pp_model, pp_cfg, pp_mesh, batches)

            np.testing.assert_allclose(pp_dx, ref_dx, rtol=2e-4, atol=2e-4)
            pipe_dw = pp_dw["decoder"]["pipeline_module"]["layers"]
            for seq_idx, row, s, sub_i in active_map:
              sub_dw = jax.tree.map(lambda arr, r=row, st=s: arr[r, st], pipe_dw[f"layers_{sub_i}"])
              ref_layer_dw = ref_dw["decoder"][f"layers_{seq_idx}"]
              for (k_path, g_pp), (_, g_ref) in zip(
                  jax.tree_util.tree_leaves_with_path(sub_dw),
                  jax.tree_util.tree_leaves_with_path(ref_layer_dw),
                  strict=True,
              ):
                np.testing.assert_allclose(
                    g_pp, g_ref, rtol=3e-4, atol=3e-4, err_msg=f"TP2/{sched}/{slw_mode} layer {seq_idx} {k_path}"
                )
            np.testing.assert_allclose(pp_losses, ref_losses, rtol=3e-4, atol=3e-4)

  def test_uneven_masked_tail_layers_pp1_parity_and_exact_zero_inactive_grads(self):
    """(c) Verifies 6 real layers across PP=2, R=2, L=2 (8 slots) vs PP=1 6L (dx, dw, 0 inactive grad, 5-step losses)."""
    with _use_4_devices():
      batches = _make_synthetic_batches(num_steps=5, batch_size=8, seq_len=16, vocab_size=64)
      for decoder_block in ("llama2", "qwen3_moe"):
        ref_extra = (
            {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 2}
            if decoder_block == "qwen3_moe"
            else {"ici_fsdp_parallelism": 4}
        )
        ref_cfg = _make_cfg(
            run_name=f"ref_uneven_{decoder_block}",
            decoder_block=decoder_block,
            base_num_decoder_layers=6,
            ici_pipeline_parallelism=1,
            **ref_extra,
        )
        ref_model, ref_mesh = _build_transformer(ref_cfg)
        ref_l0, ref_dx, ref_dw, ref_losses = _run_step0_grads_and_5step_losses(ref_model, ref_cfg, ref_mesh, batches)

        pp_extra = (
            {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 1}
            if decoder_block == "qwen3_moe"
            else {"ici_fsdp_parallelism": 2}
        )
        gpipe_ref: tuple[np.ndarray, list[float]] | None = None
        for sched in ALL_SCHEDULES:
          with self.subTest(decoder_block=decoder_block, schedule=sched):
            pp_cfg = _make_cfg(
                run_name=f"pp_uneven_{decoder_block}_{sched}",
                decoder_block=decoder_block,
                pipeline_schedule=sched,
                base_num_decoder_layers=8,
                pipeline_parallel_layers=8,
                real_pipeline_parallel_layers=6,
                ici_pipeline_parallelism=2,
                num_pipeline_repeats=2,
                num_layers_per_pipeline_stage=2,
                num_pipeline_microbatches=4,
                **pp_extra,
            )
            pp_model, pp_mesh = _build_transformer(pp_cfg)
            active_map = _copy_pp1_weights_to_pp(
                ref_model,
                pp_model,
                pp_mesh,
                schedule=sched,
                num_stages=2,
                num_repeats=2,
                layers_per_stage=2,
                real_pp_layers=6,
            )
            self.assertEqual(len(active_map), 6)

            pp_l0, pp_dx, pp_dw, pp_losses = _run_step0_grads_and_5step_losses(pp_model, pp_cfg, pp_mesh, batches)
            loss_tol = 2e-5 if decoder_block == "llama2" else 3e-4
            np.testing.assert_allclose(pp_l0, ref_l0, rtol=loss_tol, atol=loss_tol)
            np.testing.assert_allclose(pp_dx, ref_dx, rtol=2e-4, atol=2e-4)
            if sched == "gpipe":
              gpipe_ref = (pp_dx, pp_losses)
            elif gpipe_ref is not None:
              # Across identical M=4 microbatches, V-schedules match GPipe (including MoE aux loss) to < 1e-5.
              np.testing.assert_allclose(pp_dx, gpipe_ref[0], rtol=1e-5, atol=1e-5)
              np.testing.assert_allclose(pp_losses, gpipe_ref[1], rtol=1e-5, atol=1e-5)

            pipe_dw = pp_dw["decoder"]["pipeline_module"]["layers"]
            for seq_idx, row, s, sub_i in active_map:
              sub_dw = jax.tree.map(lambda arr, r=row, st=s: arr[r, st], pipe_dw[f"layers_{sub_i}"])
              ref_layer_dw = ref_dw["decoder"][f"layers_{seq_idx}"]
              for (k_path, g_pp), (_, g_ref) in zip(
                  jax.tree_util.tree_leaves_with_path(sub_dw),
                  jax.tree_util.tree_leaves_with_path(ref_layer_dw),
                  strict=True,
              ):
                np.testing.assert_allclose(
                    g_pp, g_ref, rtol=3e-4, atol=3e-4, err_msg=f"uneven {decoder_block}/{sched} layer {seq_idx} {k_path}"
                )

            # Verify BOTH masked inactive tail slots (chunks c=2 and c=3, sub_i=1) have EXACT 0.0 gradients!
            for inactive_chunk in (2, 3):
              row, s = _chunk_to_slot(sched, 2, inactive_chunk)
              inact_dw = jax.tree.map(lambda arr, r=row, st=s: arr[r, st], pipe_dw["layers_1"])
              for k_path, g_inact in jax.tree_util.tree_leaves_with_path(inact_dw):
                np.testing.assert_array_equal(
                    g_inact,
                    np.zeros_like(g_inact),
                    err_msg=f"Non-zero grad on inactive tail chunk {inactive_chunk} ({decoder_block}/{sched}) {k_path}",
                )

            np.testing.assert_allclose(pp_losses, ref_losses, rtol=3e-4, atol=3e-4)

  def test_pre_pipeline_homogeneous_outside_layers_with_unscanned_remat_pp1_parity(self):
    """Verifies pre-pipeline `layers_outside_pipeline` (2 pre + 4 V-PP = 6L) matches PP=1 6L with unscanned remat."""
    with _use_4_devices():
      batches = _make_synthetic_batches(num_steps=5, batch_size=8, seq_len=16, vocab_size=64)
      ref_cfg = _make_cfg(
          run_name="ref_pre_pp",
          decoder_block="llama2",
          base_num_decoder_layers=6,
          ici_pipeline_parallelism=1,
          ici_fsdp_parallelism=4,
      )
      ref_model, ref_mesh = _build_transformer(ref_cfg)
      _, ref_dx, _, ref_losses = _run_step0_grads_and_5step_losses(ref_model, ref_cfg, ref_mesh, batches)

      for sched in V_SCHEDULES:
        with self.subTest(schedule=sched):
          pp_cfg = _make_cfg(
              run_name=f"pp_pre_{sched}",
              decoder_block="llama2",
              pipeline_schedule=sched,
              base_num_decoder_layers=6,
              pipeline_parallel_layers=4,
              ici_pipeline_parallelism=2,
              ici_fsdp_parallelism=2,
              num_pipeline_repeats=2,
              num_layers_per_pipeline_stage=1,
              num_pipeline_microbatches=4,
              scan_layers=False,
          )
          pp_model, pp_mesh = _build_transformer(pp_cfg)
          _copy_pp1_weights_to_pp(
              ref_model,
              pp_model,
              pp_mesh,
              schedule=sched,
              num_stages=2,
              num_repeats=2,
              layers_per_stage=1,
              pre_pp_layers=2,
          )
          _, pp_dx, _, pp_losses = _run_step0_grads_and_5step_losses(pp_model, pp_cfg, pp_mesh, batches)
          np.testing.assert_allclose(pp_dx, ref_dx, rtol=2e-4, atol=2e-4)
          np.testing.assert_allclose(pp_losses, ref_losses, rtol=3e-4, atol=3e-4)


  def test_zbv_shard_local_w_auto_thresholds_moe_and_dense(self):
    """Verifies `pipeline_zbv_shard_local_w="auto"` enables L<4 for routed MoE and L<10 for pure-dense stages."""
    with _use_4_devices():
      # Routed MoE stages: enabled for L <= 3, automatically disabled for L >= 4 (e.g. L=4, L=8, L=12).
      for l_cnt, expected in ((1, True), (3, True), (4, False), (8, False), (12, False)):
        moe_cfg = _make_cfg(
            run_name=f"slw_moe_l{l_cnt}",
            decoder_block="qwen3_moe",
            pipeline_schedule="dualpipe_v",
            pipeline_zbv_shard_local_w="auto",
            base_num_decoder_layers=4 * l_cnt,
            ici_pipeline_parallelism=2,
            ici_expert_parallelism=2,
            ici_fsdp_parallelism=1,
            num_pipeline_repeats=2,
            num_layers_per_pipeline_stage=l_cnt,
            num_pipeline_microbatches=4,
        )
        self.assertEqual(
            v_pipeline.resolve_zbv_shard_local_w(moe_cfg, has_moe_records=True),
            expected,
            f"MoE L={l_cnt} auto mismatch",
        )

      # Pure-dense stages: enabled for L <= 9, automatically disabled for L >= 10 (e.g. L=10, L=16).
      for l_cnt, expected in ((1, True), (9, True), (10, False), (16, False)):
        dense_cfg = _make_cfg(
            run_name=f"slw_dense_l{l_cnt}",
            decoder_block="llama2",
            pipeline_schedule="dualpipe_v",
            pipeline_zbv_shard_local_w="auto",
            base_num_decoder_layers=4 * l_cnt,
            ici_pipeline_parallelism=2,
            ici_fsdp_parallelism=2,
            num_pipeline_repeats=2,
            num_layers_per_pipeline_stage=l_cnt,
            num_pipeline_microbatches=4,
        )
        self.assertEqual(
            v_pipeline.resolve_zbv_shard_local_w(dense_cfg, has_moe_records=False),
            expected,
            f"Dense L={l_cnt} auto mismatch",
        )

      # Explicit "true" / "false" overrides take precedence regardless of stage type or L.
      cfg_force_true = _make_cfg(
          run_name="slw_force_true",
          decoder_block="qwen3_moe",
          pipeline_schedule="dualpipe_v",
          pipeline_zbv_shard_local_w="true",
          base_num_decoder_layers=32,
          ici_pipeline_parallelism=2,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=1,
          num_pipeline_repeats=2,
          num_layers_per_pipeline_stage=8,
          num_pipeline_microbatches=4,
      )
      self.assertTrue(v_pipeline.resolve_zbv_shard_local_w(cfg_force_true, has_moe_records=True))
      self.assertTrue(v_pipeline.resolve_zbv_shard_local_w(cfg_force_true, has_moe_records=False))

      cfg_force_false = _make_cfg(
          run_name="slw_force_false",
          decoder_block="qwen3_moe",
          pipeline_schedule="dualpipe_v",
          pipeline_zbv_shard_local_w="false",
          base_num_decoder_layers=4,
          ici_pipeline_parallelism=2,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=1,
          num_pipeline_repeats=2,
          num_layers_per_pipeline_stage=1,
          num_pipeline_microbatches=4,
      )
      self.assertFalse(v_pipeline.resolve_zbv_shard_local_w(cfg_force_false, has_moe_records=True))
      self.assertFalse(v_pipeline.resolve_zbv_shard_local_w(cfg_force_false, has_moe_records=False))


if __name__ == "__main__":
  unittest.main()
