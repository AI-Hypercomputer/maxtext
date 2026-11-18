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

"""Integration tests for Qwen3-MoE and Qwen3.5 expert PartitionSpec preservation and parity under FSDP AG-once and BSW."""

import sys
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import pipeline
from maxtext.models import qwen3
from maxtext.models import qwen3_5
from maxtext.utils import maxtext_utils
from maxtext.utils import pipeline_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path

pytestmark = [pytest.mark.integration_test]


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
    all_operands = jax.lax.all_gather(
        operand, axis_name=axis_name, axis_index_groups=axis_index_groups
    )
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


def _path_to_keys(path) -> tuple[str, ...]:
    return tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)


def _spec_axes(spec) -> set[str]:
    if not isinstance(spec, P):
        return set()
    axes: set[str] = set()
    for entry in spec:
        if isinstance(entry, str):
            axes.add(entry)
        elif isinstance(entry, (tuple, list)):
            axes.update(a for a in entry if isinstance(a, str))
    return axes


def _extract_raw_arrays(state_tree):
    return jax.tree.map(
        lambda v: v.value if isinstance(v, nnx.Variable) else v,
        state_tree,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )


def _inject_raw_arrays(template_state, raw_tree):
    return jax.tree.map(
        lambda tmpl, arr: tmpl.replace(value=arr)
        if isinstance(tmpl, nnx.Variable)
        else arr,
        template_state,
        raw_tree,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )


def _slice_stage_rest(
    rest_template,
    pipe_rest_raw,
    r_idx: int,
    s_idx: int,
    num_repeats: int,
    num_stages: int,
):
    def _slice_leaf(tmpl, src):
        arr = src
        if (
            hasattr(arr, "shape")
            and arr.ndim >= 2
            and arr.shape[:2] == (num_repeats, num_stages)
        ):
            arr = arr[r_idx, s_idx]
        elif (
            num_repeats == 1
            and hasattr(arr, "shape")
            and arr.ndim >= 1
            and arr.shape[0] == num_stages
        ):
            arr = arr[s_idx]
        if isinstance(tmpl, nnx.Variable):
            return tmpl.replace(value=arr)
        return arr

    return jax.tree.map(
        _slice_leaf,
        rest_template,
        pipe_rest_raw,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )


class PipelineBswQwenTest(unittest.TestCase):
    """Verifies ROUTED_MOE_MODULE_NAMES PartitionSpecs and output/gradient parity on Qwen3-MoE and Qwen3.5."""

    def _make_qwen3_moe_config(
        self,
        *,
        run_name: str,
        num_stages: int = 2,
        ep: int = 2,
        fsdp: int = 2,
        num_layers: int = 4,
        num_microbatches: int = 4,
        per_device_batch_size: float = 1.0,
        ag_once: bool = False,
        ag_per_repeat: bool = False,
        bsw_phase_split: bool = False,
        dtype: str = "float32",
        megablox: bool = False,
    ):
        hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
        emb_dim = 256 if megablox else 64
        mlp_dim = 256 if megablox else 128
        head_dim = 64 if megablox else 32
        return pyconfig.initialize(
            [sys.argv[0], get_test_config_path()],
            run_name=run_name,
            hardware=hardware,
            enable_checkpointing=False,
            enable_goodput_recording=False,
            decoder_block="qwen3_moe",
            dtype=dtype,
            weight_dtype="float32",
            matmul_precision="highest" if dtype == "float32" else "default",
            base_emb_dim=emb_dim,
            base_mlp_dim=mlp_dim,
            base_moe_mlp_dim=mlp_dim,
            base_num_query_heads=4,
            base_num_kv_heads=2,
            head_dim=head_dim,
            vocab_size=128,
            normalization_layer_epsilon=1e-6,
            use_qk_norm=True,
            num_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            sparse_matmul=True,
            megablox=megablox,
            capacity_factor=-1.0,
            load_balance_loss_weight=0.01,
            max_target_length=32,
            per_device_batch_size=per_device_batch_size,
            base_num_decoder_layers=num_layers,
            num_layers_per_pipeline_stage=1,
            ici_pipeline_parallelism=num_stages,
            ici_expert_parallelism=ep,
            ici_fsdp_parallelism=fsdp,
            allow_split_physical_axes=True,
            num_pipeline_microbatches=num_microbatches,
            scan_layers=False,
            scan_layers_per_stage=False,
            pipeline_fsdp_ag_once=ag_once,
            pipeline_fsdp_ag_per_repeat=ag_per_repeat,
            pipeline_bsw_phase_split=bsw_phase_split,
        )

    def _make_qwen3_5_config(
        self,
        *,
        run_name: str,
        num_stages: int = 2,
        ep: int = 2,
        fsdp: int = 2,
        num_layers: int = 4,
        num_microbatches: int = 4,
        per_device_batch_size: float = 1.0,
        ag_once: bool = False,
        ag_per_repeat: bool = False,
        bsw_phase_split: bool = False,
        dtype: str = "float32",
        megablox: bool = False,
    ):
        hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
        emb_dim = 256 if megablox else 64
        mlp_dim = 256 if megablox else 128
        head_dim = 64 if megablox else 32
        return pyconfig.initialize(
            [sys.argv[0], get_test_config_path()],
            run_name=run_name,
            hardware=hardware,
            enable_checkpointing=False,
            enable_goodput_recording=False,
            decoder_block="qwen3_5",
            dtype=dtype,
            weight_dtype="float32",
            matmul_precision="highest" if dtype == "float32" else "default",
            base_emb_dim=emb_dim,
            base_mlp_dim=mlp_dim,
            base_moe_mlp_dim=mlp_dim,
            base_num_query_heads=4,
            base_num_kv_heads=2,
            head_dim=head_dim,
            vocab_size=128,
            normalization_layer_epsilon=1e-6,
            num_experts=4,
            shared_experts=1,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            inhomogeneous_layer_cycle_interval=4,
            gdn_conv_kernel_dim=4,
            gdn_key_head_dim=16,
            gdn_value_head_dim=16,
            gdn_num_key_heads=2,
            gdn_num_value_heads=4,
            gdn_chunk_size=16,
            partial_rotary_factor=0.25,
            sparse_matmul=True,
            megablox=megablox,
            capacity_factor=-1.0,
            load_balance_loss_weight=0.01,
            max_target_length=32,
            per_device_batch_size=per_device_batch_size,
            base_num_decoder_layers=num_layers,
            num_layers_per_pipeline_stage=1,
            ici_pipeline_parallelism=num_stages,
            ici_expert_parallelism=ep,
            ici_fsdp_parallelism=fsdp,
            allow_split_physical_axes=True,
            num_pipeline_microbatches=num_microbatches,
            scan_layers=False,
            scan_layers_per_stage=False,
            pipeline_fsdp_ag_once=ag_once,
            pipeline_fsdp_ag_per_repeat=ag_per_repeat,
            pipeline_bsw_phase_split=bsw_phase_split,
        )

    def _verify_routed_expert_specs(
        self, config, stage_factory_fn, routed_module_key: str, has_shared_expert: bool
    ):
        devices_array = maxtext_utils.create_device_mesh(config)
        mesh = Mesh(devices_array, config.mesh_axes)
        stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, config.shard_mode)

        def stage_factory(rngs):
            return stage_factory_fn(config, stage_mesh, rngs)

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
            pipe = pipeline.create_nnx_pipeline(
                config=config,
                stage_factory=stage_factory,
                mesh=mesh,
                rngs=nnx.Rngs(params=0),
            )
            logical_spec = pipe.get_weight_sharding()
            physical_full = sharding.logical_to_mesh(
                logical_spec, mesh=mesh, rules=config.logical_axis_rules
            )
            logical_no_rep = pipe.get_logical_spec_repeats_removed(logical_spec)
            physical_no_rep = sharding.logical_to_mesh(
                logical_no_rep, mesh=mesh, rules=config.logical_axis_rules
            )

            # 1. Check derive_stage_weight_partition_specs (used by BSW / ag_per_repeat).
            bsw_specs = pipeline_utils.derive_stage_weight_partition_specs(
                physical_no_rep, ["fsdp", "fsdp_transpose", "context"]
            )
            leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(
                bsw_specs, is_leaf=pipeline_utils.is_spec_leaf
            )
            saw_routed_experts = 0
            saw_shared_experts = 0
            saw_attention = 0
            for path, spec in leaves_with_path:
                keys = _path_to_keys(path)
                axes = _spec_axes(spec)
                self.assertNotIn(
                    "fsdp", axes, f"fsdp must be stripped in BSW spec at {keys}: {spec}"
                )
                self.assertNotIn(
                    "fsdp_transpose",
                    axes,
                    f"fsdp_transpose must be stripped in BSW spec at {keys}: {spec}",
                )
                if routed_module_key in keys and keys[-1] in ("wi_0", "wi_1", "wo"):
                    saw_routed_experts += 1
                    self.assertIn(
                        "expert",
                        axes,
                        f"Routed expert weight {keys} MUST preserve 'expert' PartitionSpec under BSW, got {spec}",
                    )
                elif has_shared_expert and (
                    "shared_expert" in keys or "shared_expert_gate" in keys
                ):
                    saw_shared_experts += 1
                    self.assertNotIn(
                        "expert",
                        axes,
                        f"Sibling shared_expert weight {keys} must strip 'expert' under BSW, got {spec}",
                    )
                elif (
                    any(k in keys for k in ("self_attention", "attention"))
                    and keys[-1] == "kernel"
                ):
                    saw_attention += 1
                    self.assertNotIn(
                        "expert",
                        axes,
                        f"Attention weight {keys} must strip 'expert' under BSW, got {spec}",
                    )

            self.assertEqual(
                saw_routed_experts,
                3,
                f"Expected wi_0, wi_1, wo under {routed_module_key}",
            )
            self.assertGreater(saw_attention, 0, "Expected attention kernel leaves")
            if has_shared_expert:
                self.assertGreater(
                    saw_shared_experts, 0, "Expected shared_expert leaves on Qwen3.5"
                )

            # 2. Check runtime shardings produced by all_gather_over_fsdp (ag_once) or BSW (ag_per_repeat).
            _, layers_params, _, _ = nnx.split(
                pipe.layers, pipeline_utils.is_static_param, nnx.Intermediate, ...
            )
            if config.pipeline_fsdp_ag_once:
                gathered = pipe.all_gather_over_fsdp(layers_params, logical_spec)
                param_leaves, _ = jax.tree_util.tree_flatten_with_path(
                    gathered, is_leaf=lambda x: isinstance(x, nnx.Variable)
                )
                for path, var in param_leaves:
                    keys = _path_to_keys(path)
                    spec = jax.typeof(var.value).sharding.spec
                    axes = _spec_axes(spec)
                    self.assertNotIn(
                        "fsdp", axes, f"ag_once must strip 'fsdp' at {keys}: {spec}"
                    )
                    if routed_module_key in keys and keys[-1] in ("wi_0", "wi_1", "wo"):
                        self.assertIn(
                            "expert",
                            axes,
                            f"ag_once must preserve 'expert' at {keys}: {spec}",
                        )

            if config.pipeline_fsdp_ag_per_repeat:
                assert isinstance(pipe, pipeline.NNXCircularPipeline)
                rep_weights = pipe.from_all_variables_to_repeat_weights(
                    layers_params, jnp.int32(0)
                )
                for use_shardmap in (False, True):
                    bsw_slot = pipe.from_repeat_weights_to_bsw(
                        rep_weights, physical_full, use_shardmap=use_shardmap
                    )
                    slot_leaves, _ = jax.tree_util.tree_flatten_with_path(
                        bsw_slot, is_leaf=lambda x: isinstance(x, nnx.Variable)
                    )
                    for path, var in slot_leaves:
                        keys = _path_to_keys(path)
                        spec = jax.typeof(var.value).sharding.spec
                        axes = _spec_axes(spec)
                        self.assertNotIn(
                            "fsdp",
                            axes,
                            f"BSW (shardmap={use_shardmap}) must strip 'fsdp' at {keys}: {spec}",
                        )
                        if routed_module_key in keys and keys[-1] in (
                            "wi_0",
                            "wi_1",
                            "wo",
                        ):
                            self.assertIn(
                                "expert",
                                axes,
                                f"BSW (shardmap={use_shardmap}) must preserve 'expert' at {keys}: {spec}",
                            )
                        elif has_shared_expert and (
                            "shared_expert" in keys or "shared_expert_gate" in keys
                        ):
                            self.assertNotIn(
                                "expert",
                                axes,
                                f"BSW (shardmap={use_shardmap}) must strip 'expert' on shared_expert at {keys}: {spec}",
                            )

                selected = pipe.get_current_weights_from_bsw(
                    (bsw_slot, bsw_slot), jnp.int32(0), physical_no_rep
                )
                sel_leaves, _ = jax.tree_util.tree_flatten_with_path(
                    selected, is_leaf=lambda x: isinstance(x, nnx.Variable)
                )
                for path, var in sel_leaves:
                    keys = _path_to_keys(path)
                    axes = _spec_axes(jax.typeof(var.value).sharding.spec)
                    if routed_module_key in keys and keys[-1] in ("wi_0", "wi_1", "wo"):
                        self.assertIn(
                            "expert",
                            axes,
                            f"get_current_weights_from_bsw must keep 'expert' at {keys}",
                        )

    def _assert_output_and_grad_parity_vs_non_pp(
        self,
        config,
        stage_factory_fn,
        *,
        rtol: float = 1e-4,
        atol: float = 1e-4,
    ):
        devices_array = maxtext_utils.create_device_mesh(config)
        mesh = Mesh(devices_array, config.mesh_axes)
        stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, config.shard_mode)

        def stage_factory(rngs):
            return stage_factory_fn(config, stage_mesh, rngs)

        batch_size = config.micro_batch_size_to_train_on
        seq_len = config.max_target_length
        emb_dim = config.emb_dim
        num_stages = config.ici_pipeline_parallelism * config.dcn_pipeline_parallelism
        num_repeats = config.num_pipeline_repeats

        rng = np.random.default_rng(123)
        inputs_np = (rng.standard_normal((batch_size, seq_len, emb_dim)) * 0.2).astype(
            np.float32
        )
        target_w_np = (
            rng.standard_normal((batch_size, seq_len, emb_dim)) * 0.2
        ).astype(np.float32)
        positions_np = np.broadcast_to(
            np.arange(seq_len, dtype=np.int32), (batch_size, seq_len)
        ).copy()
        seg_ids_np = np.ones((batch_size, seq_len), dtype=np.int32)
        # Mask trailing tokens unevenly across microbatches to exercise real segmentation masks.
        seg_ids_np[0, -5:] = 0
        if batch_size > 2:
            seg_ids_np[-1, -11:] = 0

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
            inputs = jnp.asarray(inputs_np, dtype=config.dtype)
            target_w = jnp.asarray(target_w_np, dtype=jnp.float32)
            positions = jnp.asarray(positions_np)
            seg_ids = jnp.asarray(seg_ids_np)

            pipe = pipeline.create_nnx_pipeline(
                config=config,
                stage_factory=stage_factory,
                mesh=mesh,
                rngs=nnx.Rngs(params=0, dropout=1),
            )
            logical_spec = pipe.get_weight_sharding(
                inputs, seg_ids, positions, True, MODEL_MODE_TRAIN
            )
            pipe_graphdef, pipe_params_state, pipe_rest_state = nnx.split(
                pipe, nnx.Param, ...
            )
            raw_pipe_params = _extract_raw_arrays(pipe_params_state)

            # Build single-stage reference template to run sequential 2*S non-PP layers.
            single_stage = stage_factory(nnx.Rngs(params=0, dropout=1))
            single_graphdef, single_params_tmpl, single_rest_tmpl = nnx.split(
                single_stage, nnx.Param, ...
            )
            _, layers_params_tmpl, layers_rest_state = nnx.split(
                pipe.layers, nnx.Param, ...
            )
            del layers_params_tmpl
            raw_layers_rest = _extract_raw_arrays(layers_rest_state)

            def pipe_loss_fn(raw_params, x):
                p_state = _inject_raw_arrays(pipe_params_state, raw_params)
                local_pipe = nnx.merge(pipe_graphdef, p_state, pipe_rest_state)
                out = local_pipe(
                    x,
                    seg_ids,
                    positions,
                    True,
                    MODEL_MODE_TRAIN,
                    logical_partition_spec=logical_spec,
                )
                loss = jnp.sum(out.astype(jnp.float32) * target_w) / float(
                    batch_size * seq_len
                )
                return loss, out

            def seq_loss_fn(raw_params, x):
                # raw_params has key 'layers' inside pipe_params_state.
                raw_layer_params = raw_params["layers"]
                h = x
                for layer_idx in range(num_repeats * num_stages):
                    r_idx, s_idx = divmod(layer_idx, num_stages)
                    cur_raw_p = jax.tree.map(
                        lambda arr, r=r_idx, s=s_idx: arr[r, s]
                        if num_repeats > 1
                        else arr[s],
                        raw_layer_params,
                    )
                    cur_p_state = _inject_raw_arrays(single_params_tmpl, cur_raw_p)
                    cur_r_state = _slice_stage_rest(
                        single_rest_tmpl,
                        raw_layers_rest,
                        r_idx,
                        s_idx,
                        num_repeats,
                        num_stages,
                    )
                    stage_mod = nnx.merge(single_graphdef, cur_p_state, cur_r_state)
                    stage_out = stage_mod(h, seg_ids, positions, True, MODEL_MODE_TRAIN)
                    h = stage_out[0] if isinstance(stage_out, tuple) else stage_out
                loss = jnp.sum(h.astype(jnp.float32) * target_w) / float(
                    batch_size * seq_len
                )
                return loss, h

            (pipe_loss, pipe_out), (d_pipe_params, d_pipe_x) = jax.jit(
                jax.value_and_grad(pipe_loss_fn, argnums=(0, 1), has_aux=True)
            )(raw_pipe_params, inputs)
            (seq_loss, seq_out), (d_seq_params, d_seq_x) = jax.jit(
                jax.value_and_grad(seq_loss_fn, argnums=(0, 1), has_aux=True)
            )(raw_pipe_params, inputs)

            np.testing.assert_allclose(
                float(pipe_loss), float(seq_loss), rtol=rtol, atol=atol
            )
            np.testing.assert_allclose(
                np.asarray(pipe_out, dtype=np.float32),
                np.asarray(seq_out, dtype=np.float32),
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                np.asarray(d_pipe_x, dtype=np.float32),
                np.asarray(d_seq_x, dtype=np.float32),
                rtol=rtol,
                atol=atol,
            )

            pipe_grad_leaves, _ = jax.tree_util.tree_flatten_with_path(d_pipe_params)
            seq_grad_leaves, _ = jax.tree_util.tree_flatten_with_path(d_seq_params)
            self.assertEqual(len(pipe_grad_leaves), len(seq_grad_leaves))
            for (path, g_pipe), (_, g_seq) in zip(pipe_grad_leaves, seq_grad_leaves):
                keys = _path_to_keys(path)
                g_p = np.asarray(g_pipe, dtype=np.float32)
                g_s = np.asarray(g_seq, dtype=np.float32)
                np.testing.assert_allclose(
                    g_p,
                    g_s,
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"Parameter leaf gradient mismatch at {keys}",
                )

    def test_routed_moe_module_names_and_qwen3_moe_specs(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices (PP=2, EP=2, FSDP=2)")
        self.assertTrue(hasattr(pipeline_utils, "ROUTED_MOE_MODULE_NAMES"))
        expected = {"MoeBlock_0", "moe_block", "routed_experts"}
        self.assertTrue(
            expected.issubset(set(pipeline_utils.ROUTED_MOE_MODULE_NAMES)),
            f"Expected {expected} in ROUTED_MOE_MODULE_NAMES, got {pipeline_utils.ROUTED_MOE_MODULE_NAMES}",
        )

        def make_qwen3_moe(cfg, stage_mesh, rngs):
            return qwen3.Qwen3MoeDecoderLayer(
                config=cfg,
                mesh=stage_mesh,
                model_mode=MODEL_MODE_TRAIN,
                quant=None,
                rngs=rngs,
            )

        for ag_once, ag_per_repeat in ((True, False), (False, True)):
            with self.subTest(ag_once=ag_once, ag_per_repeat=ag_per_repeat):
                cfg = self._make_qwen3_moe_config(
                    run_name=f"qwen3_moe_specs_{ag_once}_{ag_per_repeat}",
                    ag_once=ag_once,
                    ag_per_repeat=ag_per_repeat,
                )
                self._verify_routed_expert_specs(
                    cfg, make_qwen3_moe, "moe_block", has_shared_expert=False
                )

    def test_qwen3_5_routed_vs_shared_expert_specs(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices (PP=2, EP=2, FSDP=2)")

        for is_full_attn in (True, False):

            def make_qwen3_5(cfg, stage_mesh, rngs, full_attn=is_full_attn):
                return qwen3_5.Qwen3_5DecoderLayer(
                    config=cfg,
                    mesh=stage_mesh,
                    model_mode=MODEL_MODE_TRAIN,
                    layer_idx=3 if full_attn else 0,
                    quant=None,
                    is_full_attention_layer=full_attn,
                    rngs=rngs,
                )

            for ag_once, ag_per_repeat in ((True, False), (False, True)):
                with self.subTest(
                    is_full_attn=is_full_attn,
                    ag_once=ag_once,
                    ag_per_repeat=ag_per_repeat,
                ):
                    cfg = self._make_qwen3_5_config(
                        run_name=f"qwen3_5_specs_{is_full_attn}_{ag_once}_{ag_per_repeat}",
                        ag_once=ag_once,
                        ag_per_repeat=ag_per_repeat,
                    )
                    self._verify_routed_expert_specs(
                        cfg, make_qwen3_5, "routed_experts", has_shared_expert=True
                    )

    def test_qwen3_moe_ag_once_and_bsw_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices (PP=2, EP=2, FSDP=2)")

        def make_qwen3_moe(cfg, stage_mesh, rngs):
            return qwen3.Qwen3MoeDecoderLayer(
                config=cfg,
                mesh=stage_mesh,
                model_mode=MODEL_MODE_TRAIN,
                quant=None,
                rngs=rngs,
            )

        cases = [
            ("ag_once", True, False, False),
            ("bsw_default", False, True, False),
            ("bsw_phase_split", False, True, True),
        ]
        for label, ag_once, ag_per_repeat, phase_split in cases:
            with self.subTest(case=label):
                cfg = self._make_qwen3_moe_config(
                    run_name=f"qwen3_moe_parity_{label}",
                    ag_once=ag_once,
                    ag_per_repeat=ag_per_repeat,
                    bsw_phase_split=phase_split,
                )
                self._assert_output_and_grad_parity_vs_non_pp(
                    cfg, make_qwen3_moe, rtol=1e-4, atol=1e-4
                )

    def test_qwen3_5_ag_once_and_bsw_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices (PP=2, EP=2, FSDP=2)")

        for is_full_attn in (True, False):

            def make_qwen3_5(cfg, stage_mesh, rngs, full_attn=is_full_attn):
                return qwen3_5.Qwen3_5DecoderLayer(
                    config=cfg,
                    mesh=stage_mesh,
                    model_mode=MODEL_MODE_TRAIN,
                    layer_idx=3 if full_attn else 0,
                    quant=None,
                    is_full_attention_layer=full_attn,
                    rngs=rngs,
                )

            for label, ag_once, ag_per_repeat in (
                ("ag_once", True, False),
                ("bsw", False, True),
            ):
                with self.subTest(is_full_attn=is_full_attn, case=label):
                    cfg = self._make_qwen3_5_config(
                        run_name=f"qwen3_5_parity_{is_full_attn}_{label}",
                        ag_once=ag_once,
                        ag_per_repeat=ag_per_repeat,
                    )
                    self._assert_output_and_grad_parity_vs_non_pp(
                        cfg, make_qwen3_5, rtol=1e-4, atol=1e-4
                    )

    @pytest.mark.tpu_only
    def test_tpu_qwen_moe_and_qwen3_5_bsw_megablox_parity(self):
        dc = jax.device_count()
        if dc < 4:
            self.skipTest("Requires >= 4 TPU devices")
        fsdp = 2 if dc >= 8 else 1
        pdbs = 1.0 if fsdp == 2 else 2.0

        def make_qwen3_moe(cfg, stage_mesh, rngs):
            return qwen3.Qwen3MoeDecoderLayer(
                config=cfg,
                mesh=stage_mesh,
                model_mode=MODEL_MODE_TRAIN,
                quant=None,
                rngs=rngs,
            )

        def make_qwen3_5(cfg, stage_mesh, rngs):
            return qwen3_5.Qwen3_5DecoderLayer(
                config=cfg,
                mesh=stage_mesh,
                model_mode=MODEL_MODE_TRAIN,
                layer_idx=3,
                quant=None,
                is_full_attention_layer=True,
                rngs=rngs,
            )

        for ag_once, ag_per_repeat in ((True, False), (False, True)):
            with self.subTest(
                model="qwen3_moe", ag_once=ag_once, ag_per_repeat=ag_per_repeat
            ):
                cfg_q3 = self._make_qwen3_moe_config(
                    run_name=f"tpu_qwen3_moe_{ag_once}_{ag_per_repeat}",
                    ep=2,
                    fsdp=fsdp,
                    per_device_batch_size=pdbs,
                    ag_once=ag_once,
                    ag_per_repeat=ag_per_repeat,
                    dtype="float32",
                    megablox=True,
                )
                self._verify_routed_expert_specs(
                    cfg_q3, make_qwen3_moe, "moe_block", has_shared_expert=False
                )
                self._assert_output_and_grad_parity_vs_non_pp(
                    cfg_q3, make_qwen3_moe, rtol=5e-4, atol=5e-4
                )

            with self.subTest(
                model="qwen3_5", ag_once=ag_once, ag_per_repeat=ag_per_repeat
            ):
                cfg_q35 = self._make_qwen3_5_config(
                    run_name=f"tpu_qwen3_5_{ag_once}_{ag_per_repeat}",
                    ep=2,
                    fsdp=fsdp,
                    per_device_batch_size=pdbs,
                    ag_once=ag_once,
                    ag_per_repeat=ag_per_repeat,
                    dtype="float32",
                    megablox=True,
                )
                self._verify_routed_expert_specs(
                    cfg_q35, make_qwen3_5, "routed_experts", has_shared_expert=True
                )
                self._assert_output_and_grad_parity_vs_non_pp(
                    cfg_q35, make_qwen3_5, rtol=5e-4, atol=5e-4
                )


if __name__ == "__main__":
    unittest.main()
