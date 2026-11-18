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

"""Comprehensive numerical parity and HLO structural audit suite for V-shape pipeline schedules."""

import contextlib
import inspect
import re
import sys
import unittest
from unittest import mock

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import normalizations
from maxtext.layers import pipeline
from maxtext.layers import pipeline_tail
from maxtext.layers import zbv_ops
from maxtext.models import deepseek
from maxtext.models import models
from maxtext.models import qwen3
from maxtext.models import simple_layer
from maxtext.trainers.pre_train import train as train_lib
from maxtext.utils import maxtext_utils
from maxtext.utils import pipeline_utils
from maxtext.utils import v_schedule
from tests.utils.test_helpers import get_test_config_path

try:
    from maxtext.layers.pipeline_tail import PipelineTail
except ImportError:
    from maxtext.layers.v_pipeline import PipelineTail  # type: ignore[no-redef]

pytestmark = [pytest.mark.integration_test]

EPS = 1e-8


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


@contextlib.contextmanager
def _use_device_subset(num_devices: int):
    """Restricts visible JAX devices to `num_devices` (e.g. 6 of 8 CPU devices for S=3 tests)."""
    real_devices = list(jax.devices())
    if len(real_devices) < num_devices:
        pytest.skip(f"Requires >= {num_devices} devices, found {len(real_devices)}")
    if len(real_devices) == num_devices:
        yield real_devices
        return
    subset = real_devices[:num_devices]
    with (
        mock.patch.object(jax, "devices", side_effect=lambda *a, **kw: subset),
        mock.patch.object(jax, "local_devices", side_effect=lambda *a, **kw: subset),
        mock.patch.object(
            jax, "device_count", side_effect=lambda *a, **kw: num_devices
        ),
        mock.patch.object(
            jax, "local_device_count", side_effect=lambda *a, **kw: num_devices
        ),
    ):
        yield subset


def _path_to_keys(path) -> tuple[str, ...]:
    return tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)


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


def _layer_to_v_slot(num_stages: int, layer_idx: int) -> tuple[int, int]:
    """Maps sequential layer index `0..2S-1` to V-storage `(k, s)` via `v_layer_storage_index`."""
    mapping = v_schedule.v_layer_storage_index(num_stages)
    inv_map = np.asarray(v_schedule.v_storage_layer_index(num_stages))
    assert inv_map.shape == (
        2,
        num_stages,
    ), f"Unexpected v_storage_layer_index shape: {inv_map.shape}"

    if (
        isinstance(mapping, tuple)
        and len(mapping) == 2
        and len(mapping[0]) == 2 * num_stages
    ):
        k_idx, s_idx = int(mapping[0][layer_idx]), int(mapping[1][layer_idx])
    else:
        arr = np.asarray(mapping)
        assert arr.shape == (
            2 * num_stages,
            2,
        ), f"Unexpected v_layer_storage_index shape: {arr.shape}"
        k_idx, s_idx = int(arr[layer_idx, 0]), int(arr[layer_idx, 1])

    # Cross-check exact closed-form bijection from V-schedule specification.
    if layer_idx < num_stages:
        exp_s = layer_idx
        exp_k = layer_idx % 2
    else:
        exp_s = 2 * num_stages - 1 - layer_idx
        exp_k = (exp_s + 1) % 2
    assert (k_idx, s_idx) == (
        exp_k,
        exp_s,
    ), f"Layer {layer_idx} (S={num_stages}): got {(k_idx, s_idx)} != {(exp_k, exp_s)}"
    assert int(inv_map[k_idx, s_idx]) == layer_idx
    return k_idx, s_idx


def _slice_v_rest(
    rest_template, pipe_rest_raw, k_idx: int, s_idx: int, num_stages: int
):
    def _slice_leaf(tmpl, src):
        arr = src
        if hasattr(arr, "shape") and arr.ndim >= 2 and arr.shape[:2] == (2, num_stages):
            arr = arr[k_idx, s_idx]
        if isinstance(tmpl, nnx.Variable):
            return tmpl.replace(value=arr)
        return arr

    return jax.tree.map(
        _slice_leaf,
        rest_template,
        pipe_rest_raw,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )


class TokenCrossEntropyTail(nnx.Module):
    """Token-wise RMSNorm + LM head + masked cross-entropy tail matching PipelineTail.module contract."""

    def __init__(self, config, mesh: Mesh, *, rngs: nnx.Rngs):
        self.config = config
        self.mesh = mesh
        self.norm = normalizations.RMSNorm(
            num_features=config.emb_dim,
            dtype=config.dtype,
            weight_dtype=config.weight_dtype,
            epsilon=config.normalization_layer_epsilon,
            kernel_axes=("norm",),
            rngs=rngs,
        )
        self.logits_dense = linears.DenseGeneral(
            in_features_shape=config.emb_dim,
            out_features_shape=config.vocab_size,
            axis=-1,
            dtype=jnp.float32,
            weight_dtype=config.weight_dtype,
            kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_vocab", "vocab"),
            matmul_precision=config.matmul_precision,
            shard_mode=config.shard_mode,
            rngs=rngs,
        )

    def __call__(self, y_rows: jax.Array, batch_rows: dict[str, jax.Array]):
        normed = self.norm(y_rows)
        logits = self.logits_dense(normed).astype(jnp.float32)
        xent_sum, z_loss_sum = pipeline_tail.masked_token_xent_sums(
            logits,
            batch_rows["targets"],
            batch_rows["targets_segmentation"],
            self.config,
            self.mesh,
        )
        return xent_sum, {"xent_sum": xent_sum, "z_loss_sum": z_loss_sum}


# ---------------------------------------------------------------------------
# HLO Parsing Helpers for Structural Assertions
# ---------------------------------------------------------------------------


def _parse_hlo_computations(hlo_text: str) -> tuple[dict[str, list[str]], str]:
    """Parses HLO text into `{computation_name: [instruction_lines]}` and returns `(comps, entry_name)`."""
    comps: dict[str, list[str]] = {}
    entry_name = ""
    cur_name: str | None = None
    header_re = re.compile(
        r"^\s*(ENTRY\s+)?%?([A-Za-z0-9_.\-]+)(?:\s*\([^)]*\).*?)?\s*\{\s*$"
    )
    close_re = re.compile(r"^\s*\}(?:,\s*execution_thread=\"[^\"]*\")?\s*$")

    for line in hlo_text.splitlines():
        m = header_re.match(line)
        if m and "HloModule" not in line:
            cur_name = m.group(2)
            comps[cur_name] = []
            if m.group(1):
                entry_name = cur_name
            continue
        if cur_name is not None:
            if close_re.match(line):
                cur_name = None
            else:
                stripped = line.strip()
                if stripped:
                    comps[cur_name].append(stripped)
    return comps, entry_name


def _collect_called_subcomputations(
    comps: dict[str, list[str]], root_comp: str, *, follow_while: bool = False
) -> list[str]:
    """Collects instruction lines in `root_comp` and transitively called subcomputations (`to_apply=`, `calls=`)."""
    visited: set[str] = set()
    lines_out: list[str] = []
    ref_re = re.compile(r"(?:to_apply|calls)=%?([A-Za-z0-9_.\-]+)")
    while_body_re = re.compile(r"\bwhile\([^)]*\).*?\bbody=%?([A-Za-z0-9_.\-]+)")

    def _visit(name: str):
        if name in visited or name not in comps:
            return
        visited.add(name)
        for ln in comps[name]:
            lines_out.append(ln)
            for sub in ref_re.findall(ln):
                _visit(sub)
            if follow_while:
                for wb in while_body_re.findall(ln):
                    _visit(wb)

    _visit(root_comp)
    return lines_out


def _find_top_level_while_bodies(
    comps: dict[str, list[str]], entry_name: str
) -> list[str]:
    """Finds top-level phase `while` loop body names in execution order starting from `ENTRY`."""
    while_re = re.compile(r"\bwhile\([^)]*\).*?\bbody=%?([A-Za-z0-9_.\-]+)")
    call_re = re.compile(
        r"\b(?:call|custom-call)\(.*?\b(?:to_apply|calls)=%?([A-Za-z0-9_.\-]+)"
    )
    bodies: list[str] = []
    visited: set[str] = set()

    def _walk(comp_name: str):
        if comp_name in visited or comp_name not in comps:
            return
        visited.add(comp_name)
        for ln in comps[comp_name]:
            wb = while_re.findall(ln)
            if wb:
                bodies.extend(wb)
            else:
                for sub in call_re.findall(ln):
                    _walk(sub)

    _walk(entry_name)
    return bodies


def _extract_collective_permute_pairs(lines: list[str]) -> list[list[tuple[int, int]]]:
    """Extracts `[(src_dev, dst_dev), ...]` for each `collective-permute` instruction in `lines`."""
    results: list[list[tuple[int, int]]] = []
    cp_re = re.compile(r"\bcollective-permute(?:-start)?\(")
    pairs_re = re.compile(r"source_target_pairs=\{(.*?)\}\}")
    pair_item_re = re.compile(r"\{(\d+)\s*,\s*(\d+)\}")

    for ln in lines:
        if not cp_re.search(ln):
            continue
        m = pairs_re.search(ln + "}")
        if not m:
            results.append([])
            continue
        pairs = [(int(a), int(b)) for a, b in pair_item_re.findall(m.group(1) + "}")]
        results.append(pairs)
    return results


def _device_id_to_stage_map(mesh: Mesh) -> dict[int, int]:
    stage_axis = mesh.axis_names.index("stage")
    mapping: dict[int, int] = {}
    for s in range(mesh.shape["stage"]):
        stage_devs = np.take(mesh.devices, s, axis=stage_axis)
        for dev in stage_devs.flat:
            mapping[int(dev.id)] = s
    return mapping


def _build_unequal_mask_batch(
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    num_microbatches: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constructs `(targets, targets_segmentation, inputs_segmentation)` with unequal non-pad token counts per microbatch."""
    targets = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int32)
    positions = np.broadcast_to(
        np.arange(seq_len, dtype=np.int32), (batch_size, seq_len)
    ).copy()
    seg = np.ones((batch_size, seq_len), dtype=np.int32)
    mb_size = batch_size // num_microbatches
    for m in range(num_microbatches):
        # Vary valid length markedly across microbatches (e.g., 25%..100% of seq_len) so per-mb vs global normalization differs.
        keep = max(2, seq_len - ((m * 5 + 3) % (seq_len - 2)))
        for b in range(m * mb_size, (m + 1) * mb_size):
            valid_len = max(2, keep - (b % 2))
            if valid_len < seq_len:
                seg[b, valid_len:] = 0
    return targets, seg, positions


class VPipelineTest(unittest.TestCase):
    """Tests numerical parity and HLO structural invariants for 1f1b_v, zb_v, and dualpipe_v."""

    def _make_config(
        self,
        *,
        run_name: str,
        schedule: str,
        decoder_block: str = "simple",
        num_stages: int = 4,
        ep: int = 1,
        fsdp: int = 1,
        num_microbatches: int = 8,
        seq_len: int = 24,
        emb_dim: int = 64,
        mlp_dim: int = 128,
        head_dim: int = 16,
        vocab_size: int = 64,
        dtype: str = "float32",
        ag_once: bool = False,
        enable_dropout: bool = False,
        dropout_rate: float = 0.0,
        routed_bias: bool = False,
        load_balance_loss_weight: float = 0.0,
        use_qk_norm: bool = False,
        megablox: bool = False,
        z_loss_multiplier: float = 1e-4,
        extra_overrides: dict | None = None,
    ):
        hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
        num_layers = 2 * num_stages
        pdbs = float(num_microbatches // num_stages)
        kwargs = dict(
            run_name=run_name,
            hardware=hardware,
            enable_checkpointing=False,
            enable_goodput_recording=False,
            pipeline_schedule=schedule,
            decoder_block=decoder_block,
            dtype=dtype,
            weight_dtype="float32",
            matmul_precision="highest" if dtype == "float32" else "default",
            attention="dot_product",
            base_emb_dim=emb_dim,
            base_mlp_dim=mlp_dim,
            base_moe_mlp_dim=mlp_dim,
            base_num_query_heads=4,
            base_num_kv_heads=2 if decoder_block == "qwen3_moe" else 4,
            head_dim=head_dim,
            vocab_size=vocab_size,
            normalization_layer_epsilon=1e-6,
            max_target_length=seq_len,
            per_device_batch_size=pdbs,
            eval_per_device_batch_size=pdbs,
            base_num_decoder_layers=num_layers,
            num_layers_per_pipeline_stage=1,
            num_pipeline_repeats=2,
            ici_pipeline_parallelism=num_stages,
            ici_expert_parallelism=ep,
            ici_fsdp_parallelism=fsdp,
            allow_split_physical_axes=True,
            num_pipeline_microbatches=num_microbatches,
            scan_layers=False,
            scan_layers_per_stage=False,
            set_remat_policy_on_pipeline_iterations=True,
            remat_policy="full",
            pipeline_fsdp_ag_once=ag_once,
            pipeline_fsdp_ag_per_repeat=False,
            pipeline_delay_activation_forwarding=False,
            enable_dropout=enable_dropout,
            dropout_rate=dropout_rate,
            z_loss_multiplier=z_loss_multiplier,
            mtp_num_layers=0,
        )
        if decoder_block == "deepseek":
            kwargs.update(
                first_num_dense_layers=0,
                attention_type="mla",
                q_lora_rank=32,
                kv_lora_rank=16,
                qk_nope_head_dim=32,
                qk_rope_head_dim=16,
                v_head_dim=32,
                num_experts=4,
                num_experts_per_tok=2,
                shared_experts=1,
                routed_scaling_factor=2.5,
                routed_score_func="softmax",
                routed_bias=routed_bias,
                routed_bias_update_rate=0.001 if routed_bias else 0.0,
                sparse_matmul=True,
                megablox=megablox,
                capacity_factor=-1.0,
                load_balance_loss_weight=load_balance_loss_weight,
            )
        elif decoder_block == "qwen3_moe":
            kwargs.update(
                use_qk_norm=use_qk_norm,
                num_experts=4,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                sparse_matmul=True,
                megablox=megablox,
                capacity_factor=-1.0,
                load_balance_loss_weight=load_balance_loss_weight,
            )
        if extra_overrides:
            kwargs.update(extra_overrides)
        return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)

    def _make_stage_factory(self, config, stage_mesh: Mesh):
        if config.decoder_block == "simple":
            return lambda rngs: simple_layer.SimpleDecoderLayer(
                config=config, mesh=stage_mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs
            )
        if config.decoder_block == "deepseek":
            return lambda rngs: deepseek.DeepSeekMoELayer(
                config=config,
                model_mode=MODEL_MODE_TRAIN,
                mesh=stage_mesh,
                rngs=rngs,
                quant=None,
            )
        if config.decoder_block == "qwen3_moe":
            return lambda rngs: qwen3.Qwen3MoeDecoderLayer(
                config=config,
                mesh=stage_mesh,
                model_mode=MODEL_MODE_TRAIN,
                quant=None,
                rngs=rngs,
            )
        raise ValueError(f"Unsupported decoder_block={config.decoder_block}")

    def _seed_nonzero_moe_biases(self, pipe_module, num_stages: int, num_experts: int):
        """Populates `MoEBiasVar` with distinct per-(slot, stage, expert) values so slot-indexing bugs are caught."""
        rng = np.random.default_rng(77)
        for _, node in nnx.iter_graph(pipe_module.layers):
            if (
                type(node).__name__ == "GateLogit"
                and getattr(node, "bias", None) is not None
            ):
                bias_vals = rng.uniform(
                    -0.08, 0.08, size=(2, num_stages, num_experts)
                ).astype(node.bias.value.dtype)
                node.bias.value = jnp.asarray(bias_vals)

    def _run_parity_suite_for_config(
        self,
        config,
        *,
        deterministic: bool = True,
        check_forward_only_vs_seq: bool = True,
        check_vs_autodiff_fwd_v: bool = True,
        check_vs_sequential: bool = True,
        verify_moe_bias_and_lb: bool = False,
        fwd_tol: float = 1e-5,
        autodiff_tol: float = 1e-5,
        seq_tol: float = 1e-5,
    ):
        devices_array = maxtext_utils.create_device_mesh(config)
        mesh = Mesh(devices_array, config.mesh_axes)
        stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, config.shard_mode)
        stage_factory = self._make_stage_factory(config, stage_mesh)

        num_stages = config.ici_pipeline_parallelism * config.dcn_pipeline_parallelism
        num_mb = config.num_pipeline_microbatches
        batch_size = config.micro_batch_size_to_train_on
        seq_len = config.max_target_length
        emb_dim = config.emb_dim

        rng = np.random.default_rng(2026)
        inputs_np = (rng.standard_normal((batch_size, seq_len, emb_dim)) * 0.25).astype(
            np.float32
        )
        targets_np, targets_seg_np, positions_np = _build_unequal_mask_batch(
            rng, batch_size, seq_len, config.vocab_size, num_mb
        )

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
            inputs = jnp.asarray(inputs_np, dtype=config.dtype)
            targets = jnp.asarray(targets_np, dtype=jnp.int32)
            targets_seg = jnp.asarray(targets_seg_np, dtype=jnp.int32)
            positions = jnp.asarray(positions_np, dtype=jnp.int32)
            seg_ids = targets_seg

            pipe = pipeline.create_nnx_pipeline(
                config=config,
                stage_factory=stage_factory,
                mesh=mesh,
                rngs=nnx.Rngs(params=0, dropout=11),
            )
            if config.decoder_block == "deepseek" and config.routed_bias:
                self._seed_nonzero_moe_biases(pipe, num_stages, config.num_experts)

            tail_head = TokenCrossEntropyTail(config, mesh, rngs=nnx.Rngs(params=99))
            logical_spec = pipe.get_weight_sharding(
                inputs, seg_ids, positions, deterministic, MODEL_MODE_TRAIN
            )

            pipe_graphdef, pipe_params_state, pipe_rest_state = nnx.split(
                pipe, nnx.Param, ...
            )
            tail_graphdef, tail_params_state, tail_rest_state = nnx.split(
                tail_head, nnx.Param, ...
            )
            raw_pipe_params = _extract_raw_arrays(pipe_params_state)
            raw_tail_params = _extract_raw_arrays(tail_params_state)

            single_stage = stage_factory(nnx.Rngs(params=0, dropout=11))
            single_graphdef, single_params_tmpl, single_rest_tmpl = nnx.split(
                single_stage, nnx.Param, ...
            )
            _, _, layers_rest_state = nnx.split(pipe.layers, nnx.Param, ...)
            raw_layers_rest = _extract_raw_arrays(layers_rest_state)

            total_weights = jnp.sum(targets_seg != 0)
            loss_scale = 1.0 / (total_weights + EPS)
            num_lb_sites = 2 * num_stages
            has_lb = config.load_balance_loss_weight > 0.0 and config.decoder_block in (
                "deepseek",
                "qwen3_moe",
            )
            uses_megatron_sum = (
                moe.uses_megatron_seq_aux_loss(config) if has_lb else False
            )
            lb_loss_scale = (
                (1.0 / float(num_mb))
                * (1.0 if uses_megatron_sum else 1.0 / float(num_lb_sites))
                if has_lb
                else 0.0
            )

            def _seq_forward(raw_p, x):
                raw_layer_p = raw_p["layers"]
                h = x
                lb_per_slot: dict[tuple[int, int], jax.Array] = {}
                bias_per_slot: dict[tuple[int, int], jax.Array] = {}
                for layer_idx in range(2 * num_stages):
                    k_idx, s_idx = _layer_to_v_slot(num_stages, layer_idx)
                    cur_raw_p = jax.tree.map(
                        lambda arr, k=k_idx, s=s_idx: arr[k, s], raw_layer_p
                    )
                    cur_p_state = _inject_raw_arrays(single_params_tmpl, cur_raw_p)
                    cur_r_state = _slice_v_rest(
                        single_rest_tmpl, raw_layers_rest, k_idx, s_idx, num_stages
                    )
                    stage_mod = nnx.merge(single_graphdef, cur_p_state, cur_r_state)
                    out = stage_mod(
                        h, seg_ids, positions, deterministic, MODEL_MODE_TRAIN
                    )
                    h = out[0] if isinstance(out, tuple) else out
                    sown = nnx.pop(stage_mod, nnx.Intermediate).to_pure_dict()
                    lb_vals = maxtext_utils.collect_intermediates_by_suffix(
                        sown, "moe_lb_loss"
                    )
                    if lb_vals:
                        lb_per_slot[(k_idx, s_idx)] = jnp.reshape(lb_vals[0], ())
                    for p_key, val in jax.tree_util.tree_leaves_with_path(sown):
                        keys = _path_to_keys(p_key)
                        if "moe_bias_updates" in keys:
                            bias_per_slot[(k_idx, s_idx)] = jnp.reshape(
                                jnp.asarray(val), (config.num_experts,)
                            )
                return h, lb_per_slot, bias_per_slot

            # 1. Forward-only V (`tail=None`) vs sequential `2S`-layer non-PP reference.
            if check_forward_only_vs_seq:

                @jax.jit
                def run_fwd_only(raw_p, x):
                    p_state = _inject_raw_arrays(pipe_params_state, raw_p)
                    local_pipe = nnx.merge(
                        pipe_graphdef, p_state, pipe_rest_state, copy=True
                    )
                    y = local_pipe(
                        x,
                        seg_ids,
                        positions,
                        deterministic,
                        MODEL_MODE_TRAIN,
                        logical_partition_spec=logical_spec,
                        tail=None,
                    )
                    sown = nnx.pop(local_pipe, nnx.Intermediate).to_pure_dict()
                    return y, sown

                @jax.jit
                def run_seq_fwd(raw_p, x):
                    return _seq_forward(raw_p, x)

                y_v, sown_v = run_fwd_only(raw_pipe_params, inputs)
                y_seq, _, _ = run_seq_fwd(raw_pipe_params, inputs)
                np.testing.assert_allclose(
                    np.asarray(y_v, dtype=np.float32),
                    np.asarray(y_seq, dtype=np.float32),
                    rtol=fwd_tol,
                    atol=fwd_tol,
                    err_msg=f"Forward-only V mismatch vs sequential 2S reference ({config.pipeline_schedule})",
                )
                del sown_v

            # 2. `v_pipeline_loss` (custom_vjp) vs `autodiff(forward-only V + per-microbatch tail)` (lb_scale=0).
            if check_vs_autodiff_fwd_v:

                def v_loss_no_lb(raw_p, raw_tp, x):
                    p_state = _inject_raw_arrays(pipe_params_state, raw_p)
                    t_state = _inject_raw_arrays(tail_params_state, raw_tp)
                    local_pipe = nnx.merge(
                        pipe_graphdef, p_state, pipe_rest_state, copy=True
                    )
                    local_tail_mod = nnx.merge(
                        tail_graphdef, t_state, tail_rest_state, copy=True
                    )
                    tail_obj = PipelineTail(
                        module=local_tail_mod,
                        batch={"targets": targets, "targets_segmentation": targets_seg},
                        loss_scale=loss_scale,
                        lb_loss_scale=0.0,
                    )
                    loss_val, _ = local_pipe(
                        x,
                        seg_ids,
                        positions,
                        deterministic,
                        MODEL_MODE_TRAIN,
                        logical_partition_spec=logical_spec,
                        tail=tail_obj,
                    )
                    return loss_val

                def autodiff_fwd_v_loss(raw_p, raw_tp, x):
                    p_state = _inject_raw_arrays(pipe_params_state, raw_p)
                    t_state = _inject_raw_arrays(tail_params_state, raw_tp)
                    local_pipe = nnx.merge(
                        pipe_graphdef, p_state, pipe_rest_state, copy=True
                    )
                    local_tail_mod = nnx.merge(
                        tail_graphdef, t_state, tail_rest_state, copy=True
                    )
                    y_all = local_pipe(
                        x,
                        seg_ids,
                        positions,
                        deterministic,
                        MODEL_MODE_TRAIN,
                        logical_partition_spec=logical_spec,
                        tail=None,
                    )
                    mb_size = batch_size // num_mb
                    y_mbs = y_all.reshape((num_mb, mb_size, seq_len, emb_dim))
                    tgt_mbs = targets.reshape((num_mb, mb_size, seq_len))
                    seg_mbs = targets_seg.reshape((num_mb, mb_size, seq_len))
                    total = jnp.float32(0.0)
                    for m in range(num_mb):
                        y_rows = (
                            y_mbs[m]
                            .reshape(
                                (mb_size, num_stages, seq_len // num_stages, emb_dim)
                            )
                            .transpose(1, 0, 2, 3)
                            .reshape(
                                (num_stages * mb_size, seq_len // num_stages, emb_dim)
                            )
                        )
                        b_rows = {
                            "targets": (
                                tgt_mbs[m]
                                .reshape((mb_size, num_stages, seq_len // num_stages))
                                .transpose(1, 0, 2)
                                .reshape((num_stages * mb_size, seq_len // num_stages))
                            ),
                            "targets_segmentation": (
                                seg_mbs[m]
                                .reshape((mb_size, num_stages, seq_len // num_stages))
                                .transpose(1, 0, 2)
                                .reshape((num_stages * mb_size, seq_len // num_stages))
                            ),
                        }
                        loss_m, _ = local_tail_mod(y_rows, b_rows)
                        total = total + loss_scale * loss_m
                    return total

                v_val, (dv_p, dv_tp, dv_x) = jax.jit(
                    jax.value_and_grad(v_loss_no_lb, argnums=(0, 1, 2))
                )(raw_pipe_params, raw_tail_params, inputs)
                ad_val, (dad_p, dad_tp, dad_x) = jax.jit(
                    jax.value_and_grad(autodiff_fwd_v_loss, argnums=(0, 1, 2))
                )(raw_pipe_params, raw_tail_params, inputs)
                np.testing.assert_allclose(
                    float(v_val), float(ad_val), rtol=autodiff_tol, atol=autodiff_tol
                )
                np.testing.assert_allclose(
                    np.asarray(dv_x, dtype=np.float32),
                    np.asarray(dad_x, dtype=np.float32),
                    rtol=autodiff_tol,
                    atol=autodiff_tol,
                    err_msg=f"Input grad mismatch vs autodiff(fwd-only V) ({config.pipeline_schedule})",
                )
                for (path, g_v), (_, g_ad) in zip(
                    jax.tree_util.tree_flatten_with_path(dv_tp)[0],
                    jax.tree_util.tree_flatten_with_path(dad_tp)[0],
                ):
                    np.testing.assert_allclose(
                        np.asarray(g_v, dtype=np.float32),
                        np.asarray(g_ad, dtype=np.float32),
                        rtol=autodiff_tol,
                        atol=autodiff_tol,
                        err_msg=f"Tail param grad mismatch at {_path_to_keys(path)} ({config.pipeline_schedule})",
                    )
                for (path, g_v), (_, g_ad) in zip(
                    jax.tree_util.tree_flatten_with_path(dv_p)[0],
                    jax.tree_util.tree_flatten_with_path(dad_p)[0],
                ):
                    np.testing.assert_allclose(
                        np.asarray(g_v, dtype=np.float32),
                        np.asarray(g_ad, dtype=np.float32),
                        rtol=autodiff_tol,
                        atol=autodiff_tol,
                        err_msg=f"Stage param grad mismatch vs autodiff(fwd-only V) at {_path_to_keys(path)} ({config.pipeline_schedule})",
                    )

            # 3. `v_pipeline_loss` (with full lb_loss_scale & sown metrics) vs Sequential `2S`-layer Non-PP Reference.
            if check_vs_sequential:

                def v_full_loss(raw_p, raw_tp, x):
                    p_state = _inject_raw_arrays(pipe_params_state, raw_p)
                    t_state = _inject_raw_arrays(tail_params_state, raw_tp)
                    local_pipe = nnx.merge(
                        pipe_graphdef, p_state, pipe_rest_state, copy=True
                    )
                    local_tail_mod = nnx.merge(
                        tail_graphdef, t_state, tail_rest_state, copy=True
                    )
                    tail_obj = PipelineTail(
                        module=local_tail_mod,
                        batch={"targets": targets, "targets_segmentation": targets_seg},
                        loss_scale=loss_scale,
                        lb_loss_scale=lb_loss_scale,
                    )
                    xent_loss, _ = local_pipe(
                        x,
                        seg_ids,
                        positions,
                        deterministic,
                        MODEL_MODE_TRAIN,
                        logical_partition_spec=logical_spec,
                        tail=tail_obj,
                    )
                    sown = nnx.pop(local_pipe, nnx.Intermediate).to_pure_dict()
                    lb_scalar = jnp.float32(0.0)
                    if has_lb:
                        lb_list = maxtext_utils.collect_intermediates_by_suffix(
                            sown, "moe_lb_loss"
                        )
                        if lb_list:
                            lb_vec = jnp.concatenate(lb_list)
                            lb_scalar = (
                                jnp.sum(lb_vec)
                                if uses_megatron_sum
                                else jnp.mean(lb_vec)
                            )
                    total_obj = xent_loss + jax.lax.stop_gradient(lb_scalar)
                    return total_obj, (xent_loss, lb_scalar, sown)

                def seq_full_loss(raw_p, raw_tp, x):
                    t_state = _inject_raw_arrays(tail_params_state, raw_tp)
                    local_tail_mod = nnx.merge(
                        tail_graphdef, t_state, tail_rest_state, copy=True
                    )
                    h, lb_per_slot, bias_per_slot = _seq_forward(raw_p, x)
                    xent_sum, _ = local_tail_mod(
                        h, {"targets": targets, "targets_segmentation": targets_seg}
                    )
                    xent_loss = loss_scale * xent_sum
                    lb_scalar = jnp.float32(0.0)
                    if has_lb and lb_per_slot:
                        lb_vals = jnp.stack(
                            [
                                lb_per_slot[(k, s)]
                                for k in range(2)
                                for s in range(num_stages)
                            ]
                        )
                        lb_scalar = (
                            jnp.sum(lb_vals) if uses_megatron_sum else jnp.mean(lb_vals)
                        )
                    return xent_loss + lb_scalar, (xent_loss, lb_scalar, bias_per_slot)

                (v_tot, (v_xent, v_lb, v_sown)), (gv_p, gv_tp, gv_x) = jax.jit(
                    jax.value_and_grad(v_full_loss, argnums=(0, 1, 2), has_aux=True)
                )(raw_pipe_params, raw_tail_params, inputs)
                (s_tot, (s_xent, s_lb, s_bias_map)), (gs_p, gs_tp, gs_x) = jax.jit(
                    jax.value_and_grad(seq_full_loss, argnums=(0, 1, 2), has_aux=True)
                )(raw_pipe_params, raw_tail_params, inputs)

                np.testing.assert_allclose(
                    float(v_xent), float(s_xent), rtol=seq_tol, atol=seq_tol
                )
                np.testing.assert_allclose(
                    float(v_tot), float(s_tot), rtol=seq_tol, atol=seq_tol
                )
                if has_lb:
                    np.testing.assert_allclose(
                        float(v_lb), float(s_lb), rtol=seq_tol, atol=seq_tol
                    )

                np.testing.assert_allclose(
                    np.asarray(gv_x, dtype=np.float32),
                    np.asarray(gs_x, dtype=np.float32),
                    rtol=seq_tol,
                    atol=seq_tol,
                    err_msg=f"Input grad mismatch vs sequential 2S ({config.pipeline_schedule})",
                )
                for (path, g_v), (_, g_s) in zip(
                    jax.tree_util.tree_flatten_with_path(gv_tp)[0],
                    jax.tree_util.tree_flatten_with_path(gs_tp)[0],
                ):
                    np.testing.assert_allclose(
                        np.asarray(g_v, dtype=np.float32),
                        np.asarray(g_s, dtype=np.float32),
                        rtol=seq_tol,
                        atol=seq_tol,
                        err_msg=f"Tail param grad mismatch vs sequential 2S at {_path_to_keys(path)} ({config.pipeline_schedule})",
                    )

                gate_grads_with_lb: list[np.ndarray] = []
                for (path, g_v), (_, g_s) in zip(
                    jax.tree_util.tree_flatten_with_path(gv_p)[0],
                    jax.tree_util.tree_flatten_with_path(gs_p)[0],
                ):
                    keys = _path_to_keys(path)
                    g_v_f32 = np.asarray(g_v, dtype=np.float32)
                    g_s_f32 = np.asarray(g_s, dtype=np.float32)
                    if "gate" in keys and keys[-1] == "kernel":
                        gate_grads_with_lb.append(g_v_f32)
                    np.testing.assert_allclose(
                        g_v_f32,
                        g_s_f32,
                        rtol=seq_tol,
                        atol=seq_tol,
                        err_msg=f"Stage param grad mismatch vs sequential 2S at {keys} ({config.pipeline_schedule})",
                    )

                if verify_moe_bias_and_lb:
                    if has_lb and check_vs_autodiff_fwd_v:
                        # Confirm `lb_loss_scale` genuinely contributed non-zero router gradients compared to `lb_loss_scale=0`.
                        gate_grads_no_lb = [
                            np.asarray(g, dtype=np.float32)
                            for path, g in jax.tree_util.tree_flatten_with_path(dv_p)[0]
                            if "gate" in _path_to_keys(path)
                            and _path_to_keys(path)[-1] == "kernel"
                        ]
                        self.assertGreater(len(gate_grads_with_lb), 0)
                        max_lb_delta = max(
                            float(np.max(np.abs(a - b)))
                            for a, b in zip(gate_grads_with_lb, gate_grads_no_lb)
                        )
                        self.assertGreater(
                            max_lb_delta,
                            1e-6,
                            "Expected load_balance_loss_weight > 0 to produce non-zero router gradient delta",
                        )

                    if config.decoder_block == "deepseek" and config.routed_bias:
                        # Verify V-sown `moe_bias_updates` [2, S, E] (raw per-expert token counts summed over microbatches)
                        # matches sequential per-layer expert counts mapped into [2, S, E] (`single_stage` shares `config` with
                        # `using_pipeline_parallelism == True`, so both emit raw per-expert counts).
                        v_bias_updates = None
                        for p_key, val in jax.tree_util.tree_leaves_with_path(v_sown):
                            keys = _path_to_keys(p_key)
                            if "moe_bias_updates" in keys:
                                v_bias_updates = np.asarray(val, dtype=np.float32)
                                break
                        self.assertIsNotNone(
                            v_bias_updates,
                            "Expected sown moe_bias_updates from DeepSeekMoELayer",
                        )
                        assert v_bias_updates is not None
                        self.assertEqual(
                            v_bias_updates.shape, (2, num_stages, config.num_experts)
                        )
                        self.assertGreater(float(np.sum(v_bias_updates)), 0.0)
                        expected_counts = np.zeros(
                            (2, num_stages, config.num_experts), dtype=np.float32
                        )
                        for k_idx in range(2):
                            for s_idx in range(num_stages):
                                expected_counts[k_idx, s_idx] = np.asarray(
                                    s_bias_map[(k_idx, s_idx)], dtype=np.float32
                                )
                        np.testing.assert_allclose(
                            v_bias_updates,
                            expected_counts,
                            rtol=1e-5,
                            atol=1e-5,
                            err_msg=f"Raw moe_bias_updates counts mismatch vs sequential 2S ({config.pipeline_schedule})",
                        )

    # -------------------------------------------------------------------------
    # CPU 8-Device Numerical Parity Tests
    # -------------------------------------------------------------------------

    def test_dense_schedules_shapes_and_ag_once_fp32_and_bf16(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        # 1. Sweep S in {2, 3, 4} and M in {S, 2S, 4S} across all 3 V schedules in fp32.
        shape_cases = [
            # (num_devices, S, fsdp, M)
            (8, 2, 4, 2),
            (8, 2, 4, 4),
            (8, 2, 4, 8),
            (6, 3, 2, 3),
            (6, 3, 2, 6),
            (6, 3, 2, 12),
            (8, 4, 2, 4),
            (8, 4, 2, 8),
            (8, 4, 2, 16),
        ]
        for num_dev, s_val, fsdp_val, m_val in shape_cases:
            for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                with self.subTest(schedule=sched, S=s_val, M=m_val, dtype="float32"):
                    with _use_device_subset(num_dev):
                        cfg = self._make_config(
                            run_name=f"dense_{sched}_s{s_val}_m{m_val}",
                            schedule=sched,
                            decoder_block="simple",
                            num_stages=s_val,
                            fsdp=fsdp_val,
                            num_microbatches=m_val,
                            seq_len=24,
                            emb_dim=32,
                            mlp_dim=64,
                            head_dim=8,
                            dtype="float32",
                            ag_once=(m_val == 2 * s_val),
                        )
                        self._run_parity_suite_for_config(
                            cfg, fwd_tol=1e-5, autodiff_tol=1e-5, seq_tol=1e-5
                        )

        # 2. Explicit pipeline_fsdp_ag_once True & False + bf16 check on S=4, M=8.
        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            for ag_once in (False, True):
                with self.subTest(schedule=sched, ag_once=ag_once, dtype="float32"):
                    cfg_f32 = self._make_config(
                        run_name=f"dense_{sched}_ag_{ag_once}_f32",
                        schedule=sched,
                        decoder_block="simple",
                        num_stages=4,
                        fsdp=2,
                        num_microbatches=8,
                        seq_len=24,
                        emb_dim=32,
                        mlp_dim=64,
                        head_dim=8,
                        dtype="float32",
                        ag_once=ag_once,
                    )
                    self._run_parity_suite_for_config(
                        cfg_f32, fwd_tol=1e-5, autodiff_tol=1e-5, seq_tol=1e-5
                    )

            with self.subTest(schedule=sched, dtype="bfloat16"):
                cfg_bf16 = self._make_config(
                    run_name=f"dense_{sched}_bf16",
                    schedule=sched,
                    decoder_block="simple",
                    num_stages=4,
                    fsdp=2,
                    num_microbatches=8,
                    seq_len=24,
                    emb_dim=32,
                    mlp_dim=64,
                    head_dim=8,
                    dtype="bfloat16",
                    ag_once=True,
                )
                self._run_parity_suite_for_config(
                    cfg_bf16,
                    check_forward_only_vs_seq=False,
                    check_vs_autodiff_fwd_v=False,
                    check_vs_sequential=True,
                    seq_tol=1e-2,
                )

    def test_deepseek_moe_ep_routed_bias_and_lb_loss_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        # Test PP=4 x EP=2 (M=4, 8) and PP=2 x EP=2 x FSDP=2 (ag_once True & False) + S=3 x EP=2 (6 devices) + bf16.
        mesh_cases = [
            # (num_dev, S, EP, FSDP, M, ag_once)
            (8, 4, 2, 1, 8, False),
            (8, 2, 2, 2, 4, True),
            (8, 2, 2, 2, 4, False),
            (6, 3, 2, 1, 6, False),
        ]
        for num_dev, s_val, ep_val, fsdp_val, m_val, ag_once in mesh_cases:
            for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                with self.subTest(
                    schedule=sched,
                    S=s_val,
                    EP=ep_val,
                    FSDP=fsdp_val,
                    M=m_val,
                    ag_once=ag_once,
                ):
                    with _use_device_subset(num_dev):
                        cfg = self._make_config(
                            run_name=f"ds_moe_{sched}_s{s_val}_ep{ep_val}_fsdp{fsdp_val}_ag{ag_once}",
                            schedule=sched,
                            decoder_block="deepseek",
                            num_stages=s_val,
                            ep=ep_val,
                            fsdp=fsdp_val,
                            num_microbatches=m_val,
                            seq_len=24,
                            emb_dim=64,
                            mlp_dim=64,
                            dtype="float32",
                            ag_once=ag_once,
                            routed_bias=True,
                            load_balance_loss_weight=0.01,
                        )
                        self._run_parity_suite_for_config(
                            cfg,
                            verify_moe_bias_and_lb=True,
                            fwd_tol=1e-5,
                            autodiff_tol=1e-5,
                            seq_tol=1e-5,
                        )

        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            with self.subTest(schedule=sched, dtype="bfloat16"):
                cfg_bf16 = self._make_config(
                    run_name=f"ds_moe_{sched}_bf16",
                    schedule=sched,
                    decoder_block="deepseek",
                    num_stages=4,
                    ep=2,
                    fsdp=1,
                    num_microbatches=8,
                    seq_len=24,
                    emb_dim=64,
                    mlp_dim=64,
                    dtype="bfloat16",
                    ag_once=False,
                    routed_bias=True,
                    load_balance_loss_weight=0.01,
                )
                self._run_parity_suite_for_config(
                    cfg_bf16,
                    check_forward_only_vs_seq=False,
                    check_vs_autodiff_fwd_v=False,
                    check_vs_sequential=True,
                    seq_tol=1e-2,
                )

    def test_qwen3_moe_ep_qk_norm_and_lb_loss_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        mesh_cases = [
            # (num_dev, S, EP, FSDP, M, ag_once)
            (8, 4, 2, 1, 8, False),
            (8, 4, 2, 1, 16, False),
            (8, 2, 2, 2, 4, True),
            (8, 2, 2, 2, 4, False),
            (6, 3, 2, 1, 6, False),
        ]
        for num_dev, s_val, ep_val, fsdp_val, m_val, ag_once in mesh_cases:
            for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                with self.subTest(
                    schedule=sched,
                    S=s_val,
                    EP=ep_val,
                    FSDP=fsdp_val,
                    M=m_val,
                    ag_once=ag_once,
                ):
                    with _use_device_subset(num_dev):
                        cfg = self._make_config(
                            run_name=f"qwen3_moe_{sched}_s{s_val}_ep{ep_val}_fsdp{fsdp_val}_m{m_val}_ag{ag_once}",
                            schedule=sched,
                            decoder_block="qwen3_moe",
                            num_stages=s_val,
                            ep=ep_val,
                            fsdp=fsdp_val,
                            num_microbatches=m_val,
                            seq_len=24,
                            emb_dim=64,
                            mlp_dim=128,
                            head_dim=16,
                            dtype="float32",
                            ag_once=ag_once,
                            use_qk_norm=True,
                            load_balance_loss_weight=0.01,
                        )
                        self._run_parity_suite_for_config(
                            cfg,
                            verify_moe_bias_and_lb=True,
                            fwd_tol=1e-5,
                            autodiff_tol=1e-5,
                            seq_tol=1e-5,
                        )

        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            with self.subTest(schedule=sched, dtype="bfloat16"):
                cfg_bf16 = self._make_config(
                    run_name=f"qwen3_moe_{sched}_bf16",
                    schedule=sched,
                    decoder_block="qwen3_moe",
                    num_stages=4,
                    ep=2,
                    fsdp=1,
                    num_microbatches=8,
                    seq_len=24,
                    emb_dim=64,
                    mlp_dim=128,
                    head_dim=16,
                    dtype="bfloat16",
                    ag_once=False,
                    use_qk_norm=True,
                    load_balance_loss_weight=0.01,
                )
                self._run_parity_suite_for_config(
                    cfg_bf16,
                    check_forward_only_vs_seq=False,
                    check_vs_autodiff_fwd_v=False,
                    check_vs_sequential=True,
                    seq_tol=1e-2,
                )

    def test_dropout_reproducibility_and_rng_advancement(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            with self.subTest(schedule=sched):
                cfg = self._make_config(
                    run_name=f"dropout_{sched}",
                    schedule=sched,
                    decoder_block="simple",
                    num_stages=4,
                    fsdp=2,
                    num_microbatches=8,
                    seq_len=24,
                    emb_dim=32,
                    mlp_dim=64,
                    head_dim=8,
                    dtype="float32",
                    enable_dropout=True,
                    dropout_rate=0.2,
                )
                # 1. Verify F and B-recompute fold identical per-microbatch keys: v_pipeline_loss == autodiff(fwd-only V).
                self._run_parity_suite_for_config(
                    cfg,
                    deterministic=False,
                    check_forward_only_vs_seq=False,
                    check_vs_autodiff_fwd_v=True,
                    check_vs_sequential=False,
                    autodiff_tol=1e-5,
                )

                # 2. Verify bit-exact reproducibility from identical initial RNG state and advancement across calls.
                devices_array = maxtext_utils.create_device_mesh(cfg)
                mesh = Mesh(devices_array, cfg.mesh_axes)
                stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, cfg.shard_mode)
                stage_factory = self._make_stage_factory(cfg, stage_mesh)
                batch_size = cfg.micro_batch_size_to_train_on
                rng = np.random.default_rng(55)
                inputs_np = (rng.standard_normal((batch_size, 24, 32)) * 0.25).astype(
                    np.float32
                )
                targets_np, targets_seg_np, positions_np = _build_unequal_mask_batch(
                    rng, batch_size, 24, cfg.vocab_size, 8
                )

                with (
                    jax.set_mesh(mesh),
                    nn_partitioning.axis_rules(cfg.logical_axis_rules),
                ):
                    x = jnp.asarray(inputs_np)
                    targets = jnp.asarray(targets_np)
                    targets_seg = jnp.asarray(targets_seg_np)
                    positions = jnp.asarray(positions_np)
                    loss_scale = 1.0 / (jnp.sum(targets_seg != 0) + EPS)

                    pipe_a = pipeline.create_nnx_pipeline(
                        config=cfg,
                        stage_factory=stage_factory,
                        mesh=mesh,
                        rngs=nnx.Rngs(params=0, dropout=7),
                    )
                    pipe_b = pipeline.create_nnx_pipeline(
                        config=cfg,
                        stage_factory=stage_factory,
                        mesh=mesh,
                        rngs=nnx.Rngs(params=0, dropout=7),
                    )
                    tail_a = TokenCrossEntropyTail(cfg, mesh, rngs=nnx.Rngs(params=9))
                    tail_b = TokenCrossEntropyTail(cfg, mesh, rngs=nnx.Rngs(params=9))
                    spec = pipe_a.get_weight_sharding(
                        x, targets_seg, positions, False, MODEL_MODE_TRAIN
                    )

                    def run_step(p_mod, t_mod):
                        gd_p, st_p, rest_p = nnx.split(p_mod, nnx.Param, ...)
                        gd_t, st_t, rest_t = nnx.split(t_mod, nnx.Param, ...)

                        def _loss(sp, st):
                            lp = nnx.merge(gd_p, sp, rest_p, copy=True)
                            lt = nnx.merge(gd_t, st, rest_t, copy=True)
                            t_obj = PipelineTail(
                                module=lt,
                                batch={
                                    "targets": targets,
                                    "targets_segmentation": targets_seg,
                                },
                                loss_scale=loss_scale,
                                lb_loss_scale=0.0,
                            )
                            val, _ = lp(
                                x,
                                targets_seg,
                                positions,
                                False,
                                MODEL_MODE_TRAIN,
                                logical_partition_spec=spec,
                                tail=t_obj,
                            )
                            new_rng = nnx.state(lp.layers, nnx.RngState)
                            return val, new_rng

                        (val, new_rng), grads = jax.value_and_grad(
                            _loss, argnums=(0, 1), has_aux=True
                        )(st_p, st_t)
                        nnx.update(p_mod.layers, new_rng)
                        return val, grads

                    loss_a1, grads_a1 = run_step(pipe_a, tail_a)
                    loss_b1, grads_b1 = run_step(pipe_b, tail_b)
                    self.assertEqual(float(loss_a1), float(loss_b1))
                    for ga, gb in zip(
                        jax.tree.leaves(grads_a1), jax.tree.leaves(grads_b1)
                    ):
                        np.testing.assert_array_equal(np.asarray(ga), np.asarray(gb))

                    # Next call on mutated pipe_a must advance the RNG key and produce a distinct dropout mask.
                    loss_a2, _ = run_step(pipe_a, tail_a)
                    self.assertNotEqual(float(loss_a1), float(loss_a2))

    def test_full_transformer_decoder_tail_integration_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        # End-to-end Transformer + NNXDecoder + PipelineTailHead + train.loss_fn parity vs non-PP Transformer.
        for logits_via_emb in (False, True):
            non_pp_cfg = pyconfig.initialize(
                [sys.argv[0], get_test_config_path()],
                run_name=f"non_pp_transformer_{logits_via_emb}",
                hardware="cpu",
                enable_checkpointing=False,
                enable_goodput_recording=False,
                decoder_block="qwen3_moe",
                dtype="float32",
                weight_dtype="float32",
                matmul_precision="highest",
                attention="dot_product",
                base_emb_dim=64,
                base_mlp_dim=128,
                base_moe_mlp_dim=128,
                base_num_query_heads=4,
                base_num_kv_heads=2,
                head_dim=16,
                vocab_size=64,
                use_qk_norm=True,
                num_experts=4,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                sparse_matmul=True,
                megablox=False,
                capacity_factor=-1.0,
                load_balance_loss_weight=0.01,
                logits_via_embedding=logits_via_emb,
                z_loss_multiplier=1e-4,
                max_target_length=24,
                per_device_batch_size=2.0,
                base_num_decoder_layers=8,
                ici_pipeline_parallelism=1,
                ici_expert_parallelism=2,
                ici_fsdp_parallelism=4,
                allow_split_physical_axes=True,
                scan_layers=False,
                enable_dropout=False,
                init_weights_seed=42,
            )
            rng = np.random.default_rng(314)
            batch_size = non_pp_cfg.micro_batch_size_to_train_on
            inputs_tok = rng.integers(0, 64, size=(batch_size, 24), dtype=np.int32)
            targets_tok, targets_seg, positions = _build_unequal_mask_batch(
                rng, batch_size, 24, 64, 8
            )
            data_np = {
                "inputs": inputs_tok,
                "inputs_position": positions,
                "inputs_segmentation": targets_seg,
                "targets": targets_tok,
                "targets_segmentation": targets_seg,
            }

            mesh_ref = Mesh(
                maxtext_utils.create_device_mesh(non_pp_cfg), non_pp_cfg.mesh_axes
            )
            with (
                jax.set_mesh(mesh_ref),
                nn_partitioning.axis_rules(non_pp_cfg.logical_axis_rules),
            ):
                model_ref = models.transformer_as_nnx(
                    config=non_pp_cfg,
                    mesh=mesh_ref,
                    quant=None,
                    model_mode=MODEL_MODE_TRAIN,
                    rngs=nnx.Rngs(params=42, dropout=0),
                )
                gd_ref, p_ref, r_ref = nnx.split(model_ref, nnx.Param, ...)
                data_ref = {k: jnp.asarray(v) for k, v in data_np.items()}

                def ref_obj(params):
                    m = nnx.merge(gd_ref, params, r_ref, copy=True)
                    loss, aux = train_lib.loss_fn(
                        m, non_pp_cfg, dict(data_ref), None, None, is_train=True
                    )
                    return loss, aux

                (ref_loss, ref_aux), ref_grads = jax.jit(
                    jax.value_and_grad(ref_obj, has_aux=True)
                )(p_ref)
                ref_grad_norm = float(
                    jnp.sqrt(
                        sum(
                            jnp.sum(jnp.square(g.astype(jnp.float32)))
                            for g in jax.tree.leaves(ref_grads)
                        )
                    )
                )
                ref_dec_raw = _extract_raw_arrays(ref_grads)["decoder"]
                ref_dec_grad_norm = float(
                    jnp.sqrt(
                        sum(
                            jnp.sum(jnp.square(g.astype(jnp.float32)))
                            for g in jax.tree.leaves(ref_dec_raw)
                        )
                    )
                )

            for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                with self.subTest(logits_via_embedding=logits_via_emb, schedule=sched):
                    v_cfg = self._make_config(
                        run_name=f"v_transformer_{sched}_{logits_via_emb}",
                        schedule=sched,
                        decoder_block="qwen3_moe",
                        num_stages=4,
                        ep=2,
                        fsdp=1,
                        num_microbatches=8,
                        seq_len=24,
                        emb_dim=64,
                        mlp_dim=128,
                        head_dim=16,
                        vocab_size=64,
                        dtype="float32",
                        use_qk_norm=True,
                        load_balance_loss_weight=0.01,
                        extra_overrides={
                            "logits_via_embedding": logits_via_emb,
                            "init_weights_seed": 42,
                            "per_device_batch_size": 2.0,
                            "eval_per_device_batch_size": 2.0,
                        },
                    )
                    mesh_v = Mesh(
                        maxtext_utils.create_device_mesh(v_cfg), v_cfg.mesh_axes
                    )
                    with (
                        jax.set_mesh(mesh_v),
                        nn_partitioning.axis_rules(v_cfg.logical_axis_rules),
                    ):
                        model_v = models.transformer_as_nnx(
                            config=v_cfg,
                            mesh=mesh_v,
                            quant=None,
                            model_mode=MODEL_MODE_TRAIN,
                            rngs=nnx.Rngs(params=42, dropout=0),
                        )
                        # Copy non-PP reference weights into model_v using `v_layer_storage_index(4)` so weights are bit-identical.
                        ref_raw = _extract_raw_arrays(p_ref)
                        v_gd, v_p, v_r = nnx.split(model_v, nnx.Param, ...)
                        v_raw = _extract_raw_arrays(v_p)
                        v_raw["token_embedder"] = jax.tree.map(
                            lambda a: jnp.asarray(np.asarray(a)),
                            ref_raw["token_embedder"],
                        )
                        v_raw["decoder"]["decoder_norm"] = jax.tree.map(
                            lambda a: jnp.asarray(np.asarray(a)),
                            ref_raw["decoder"]["decoder_norm"],
                        )
                        if not logits_via_emb:
                            v_raw["decoder"]["logits_dense"] = jax.tree.map(
                                lambda a: jnp.asarray(np.asarray(a)),
                                ref_raw["decoder"]["logits_dense"],
                            )
                        stacked_layers = {}
                        for k_idx in range(2):
                            per_stage = []
                            for s_idx in range(4):
                                layer_idx = int(
                                    v_schedule.v_storage_layer_index(4)[k_idx, s_idx]
                                )
                                per_stage.append(
                                    ref_raw["decoder"][f"layers_{layer_idx}"]
                                )
                            stacked_layers[k_idx] = jax.tree.map(
                                lambda *xs: np.stack(
                                    [np.asarray(x) for x in xs], axis=0
                                ),
                                *per_stage,
                            )
                        v_raw["decoder"]["pipeline_module"]["layers"] = jax.tree.map(
                            lambda a, b: jnp.asarray(np.stack([a, b], axis=0)),
                            stacked_layers[0],
                            stacked_layers[1],
                        )
                        v_p = _inject_raw_arrays(v_p, v_raw)
                        data_v = {k: jnp.asarray(v) for k, v in data_np.items()}

                        def v_obj(params):
                            m = nnx.merge(v_gd, params, v_r, copy=True)
                            loss, aux = train_lib.loss_fn(
                                m, v_cfg, dict(data_v), None, None, is_train=True
                            )
                            return loss, aux

                        (v_loss, v_aux), v_grads = jax.jit(
                            jax.value_and_grad(v_obj, has_aux=True)
                        )(v_p)
                        v_grad_norm = float(
                            jnp.sqrt(
                                sum(
                                    jnp.sum(jnp.square(g.astype(jnp.float32)))
                                    for g in jax.tree.leaves(v_grads)
                                )
                            )
                        )
                        v_dec_raw = _extract_raw_arrays(v_grads)["decoder"]
                        v_dec_grad_norm = float(
                            jnp.sqrt(
                                sum(
                                    jnp.sum(jnp.square(g.astype(jnp.float32)))
                                    for g in jax.tree.leaves(v_dec_raw)
                                )
                            )
                        )

                        np.testing.assert_allclose(
                            float(v_loss), float(ref_loss), rtol=1e-5, atol=1e-5
                        )
                        np.testing.assert_allclose(
                            float(v_aux["xent_sum"]),
                            float(ref_aux["xent_sum"]),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        np.testing.assert_allclose(
                            float(v_aux["z_loss"]),
                            float(ref_aux["z_loss"]),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        np.testing.assert_allclose(
                            float(v_aux["moe_lb_loss"]),
                            float(ref_aux["moe_lb_loss"]),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        np.testing.assert_allclose(
                            v_dec_grad_norm, ref_dec_grad_norm, rtol=1e-5, atol=1e-5
                        )
                        # `attend_on_embedding` (`logits_via_embedding=True`) casts `embedding_table` to bf16 internally,
                        # so per-microbatch VJP rounds `d_embedding` to bf16 once per microbatch vs once on full batch.
                        total_grad_rtol = 5e-3 if logits_via_emb else 1e-5
                        np.testing.assert_allclose(
                            v_grad_norm, ref_grad_norm, rtol=total_grad_rtol, atol=1e-5
                        )

    # -------------------------------------------------------------------------
    # Automated HLO Structural Assertions
    # -------------------------------------------------------------------------

    def _audit_pipeline_lowered_hlo(self, config):
        devices_array = maxtext_utils.create_device_mesh(config)
        mesh = Mesh(devices_array, config.mesh_axes)
        stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, config.shard_mode)
        stage_factory = self._make_stage_factory(config, stage_mesh)
        num_stages = config.ici_pipeline_parallelism * config.dcn_pipeline_parallelism
        num_mb = config.num_pipeline_microbatches
        batch_size = config.micro_batch_size_to_train_on
        seq_len = config.max_target_length
        emb_dim = config.emb_dim

        sched_spec = v_schedule.build_v_schedule(
            num_stages, num_mb, config.pipeline_schedule
        )
        expected_num_phases = len(sched_spec.phases)
        dev_to_stage = _device_id_to_stage_map(mesh)

        rng = np.random.default_rng(909)
        inputs_np = (rng.standard_normal((batch_size, seq_len, emb_dim)) * 0.2).astype(
            np.float32
        )
        targets_np, targets_seg_np, positions_np = _build_unequal_mask_batch(
            rng, batch_size, seq_len, config.vocab_size, num_mb
        )

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
            x = jnp.asarray(inputs_np, dtype=config.dtype)
            targets = jnp.asarray(targets_np)
            targets_seg = jnp.asarray(targets_seg_np)
            positions = jnp.asarray(positions_np)
            loss_scale = 1.0 / (jnp.sum(targets_seg != 0) + EPS)

            pipe = pipeline.create_nnx_pipeline(
                config=config,
                stage_factory=stage_factory,
                mesh=mesh,
                rngs=nnx.Rngs(params=0, dropout=1),
            )
            tail_head = TokenCrossEntropyTail(config, mesh, rngs=nnx.Rngs(params=5))
            logical_spec = pipe.get_weight_sharding(
                x, targets_seg, positions, True, MODEL_MODE_TRAIN
            )

            gd_p, st_p, rest_p = nnx.split(pipe, nnx.Param, ...)
            gd_t, st_t, rest_t = nnx.split(tail_head, nnx.Param, ...)
            raw_p = _extract_raw_arrays(st_p)
            raw_t = _extract_raw_arrays(st_t)

            def grad_step(rp, rt, inp):
                p_s = _inject_raw_arrays(st_p, rp)
                t_s = _inject_raw_arrays(st_t, rt)
                lp = nnx.merge(gd_p, p_s, rest_p, copy=True)
                lt = nnx.merge(gd_t, t_s, rest_t, copy=True)
                tail_obj = PipelineTail(
                    module=lt,
                    batch={"targets": targets, "targets_segmentation": targets_seg},
                    loss_scale=loss_scale,
                    lb_loss_scale=0.0,
                )
                loss_val, _ = lp(
                    inp,
                    targets_seg,
                    positions,
                    True,
                    MODEL_MODE_TRAIN,
                    logical_partition_spec=logical_spec,
                    tail=tail_obj,
                )
                return loss_val

            lowered_hlo = (
                jax.jit(jax.value_and_grad(grad_step, argnums=(0, 1, 2)))
                .lower(raw_p, raw_t, x)
                .as_text("hlo")
            )

        comps, entry_name = _parse_hlo_computations(lowered_hlo)
        self.assertTrue(entry_name, "Failed to find ENTRY computation in lowered HLO")

        # Assertion 1: Top-level `while` count matches `len(VSchedule.phases)`.
        while_bodies = _find_top_level_while_bodies(comps, entry_name)
        self.assertEqual(
            len(while_bodies),
            expected_num_phases,
            f"Expected {expected_num_phases} phase while loops for {config.pipeline_schedule} "
            f"(S={num_stages}, M={num_mb}), found {len(while_bodies)}: {while_bodies}",
        )

        # Assertion 2: Activation `collective-permute` pairs are strictly nearest-neighbor `(s, s+-1)` or self `(0,0)`/`(S-1,S-1)`,
        # ZERO wrap-around `(S-1, 0)`, and ZERO 2x even+odd double-dispatch per sub-tick.
        ring_dim_size = 2 * num_stages + 2
        ring_shape_re = re.compile(rf"\[(?:{num_stages}|1),{ring_dim_size},")
        read_op_re = re.compile(r"\b(?:dynamic-slice|slice|gather)\(([^)]+)\)")
        write_op_re = re.compile(r"\b(?:dynamic-update-slice|scatter)\(([^)]+)\)")
        a2a_re = re.compile(r"\b(?:ragged-all-to-all|all-to-all)(?:-start)?\(")

        fb_a2a_counts: list[int] = []
        fb_cp_counts: list[int] = []
        fbw_a2a_counts: list[int] = []
        fbw_cp_counts: list[int] = []
        checked_fb_ring_order = 0

        for phase_idx, (phase, body_name) in enumerate(
            zip(sched_spec.phases, while_bodies)
        ):
            body_direct_lines = comps[body_name]
            body_all_lines = _collect_called_subcomputations(
                comps, body_name, follow_while=False
            )
            cp_pair_lists = _extract_collective_permute_pairs(body_all_lines)
            a2a_count = sum(1 for ln in body_all_lines if a2a_re.search(ln))

            # Inspect phase composition to classify F, B, W activity in this 2-tick macro-step.
            comp = phase.composition
            # Support tuple-of-2 sub-tick objects/dicts/tuples regardless of field naming in VSchedule.
            sub_ticks = (
                comp[:2] if isinstance(comp, tuple) and len(comp) >= 2 else (comp,)
            )

            def _tick_has(tick_desc, attr: str) -> bool:
                if hasattr(tick_desc, attr):
                    v = getattr(tick_desc, attr)
                    return bool(v) if not isinstance(v, str) else v != "none"
                if isinstance(tick_desc, dict) and attr in tick_desc:
                    v = tick_desc[attr]
                    return bool(v) if not isinstance(v, str) else v != "none"
                return False

            has_f = any(
                _tick_has(tk, "has_f") or _tick_has(tk, "f") or _tick_has(tk, "F")
                for tk in sub_ticks
            )
            has_b = any(
                _tick_has(tk, "has_b")
                or _tick_has(tk, "b")
                or _tick_has(tk, "B")
                or _tick_has(tk, "b_mode")
                for tk in sub_ticks
            )
            has_w_pop = any(
                _tick_has(tk, "has_w")
                or _tick_has(tk, "w_pop")
                or _tick_has(tk, "wpop")
                or _tick_has(tk, "W")
                for tk in sub_ticks
            )

            # Verify every collective-permute in this phase body.
            for pairs in cp_pair_lists:
                stage_pairs = {
                    (dev_to_stage[src], dev_to_stage[dst]) for src, dst in pairs
                }
                self.assertNotIn(
                    (num_stages - 1, 0),
                    stage_pairs,
                    f"Forbidden wrap-around (S-1 -> 0) collective-permute in phase {phase_idx} ({body_name}): {stage_pairs}",
                )
                for s_src, s_dst in stage_pairs:
                    if s_src == s_dst:
                        self.assertIn(
                            s_src,
                            (0, num_stages - 1),
                            f"Self collective-permute allowed only on stage 0 or S-1, got ({s_src}, {s_dst}) in {body_name}",
                        )
                    else:
                        self.assertEqual(
                            abs(s_src - s_dst),
                            1,
                            f"Non-nearest-neighbor collective-permute ({s_src}, {s_dst}) in phase {phase_idx} ({body_name}): {stage_pairs}",
                        )

            # Verify zero 2x even+odd double-dispatch per sub-tick:
            # Each 2-tick body has at most 2 activation permutes for F + 2 for B (+ up to 2 if stream uses ppermute).
            max_allowed_cp = (2 if has_f else 0) + (2 if has_b else 0) + 2
            if not has_f and not has_b:
                # Assertion 3a: Any pure-W phase body MUST have ZERO collective-permute and ZERO all-to-all.
                self.assertEqual(
                    len(cp_pair_lists),
                    0,
                    f"Pure-W phase {phase_idx} ({body_name}) must have 0 collective-permutes, found {len(cp_pair_lists)}",
                )
                self.assertEqual(
                    a2a_count,
                    0,
                    f"Pure-W phase {phase_idx} ({body_name}) must have 0 all-to-all/ragged-all-to-all, found {a2a_count}",
                )
            else:
                self.assertLessEqual(
                    len(cp_pair_lists),
                    max_allowed_cp,
                    f"2x even+odd ppermute double-dispatch detected in phase {phase_idx} ({body_name}): "
                    f"found {len(cp_pair_lists)} collective-permutes > {max_allowed_cp}",
                )

            # Track FB (no W-pop) vs FBW (with W-pop) bodies in zb_v to verify W adds 0 collectives.
            if config.pipeline_schedule == "zb_v" and has_f and has_b:
                if has_w_pop:
                    fbw_a2a_counts.append(a2a_count)
                    fbw_cp_counts.append(len(cp_pair_lists))
                else:
                    fb_a2a_counts.append(a2a_count)
                    fb_cp_counts.append(len(cp_pair_lists))

            # Assertion 4: Inside FB / FBW bodies, `ring` read (`dynamic-slice`/`gather`) precedes `ring` write
            # (`dynamic-update-slice`/`scatter`) and does NOT read from the same sub-tick's ring write.
            if has_f and has_b:
                # Identify SSA variables holding the `[S, 2*S+2, ...]` ring carry inside `body_name` (and direct subcomps).
                ring_carry_vars: set[str] = set()
                for ln in body_direct_lines:
                    if "get-tuple-element(" in ln and ring_shape_re.search(ln):
                        lhs = ln.split("=", 1)[0].strip().lstrip("%")
                        ring_carry_vars.add(lhs)
                self.assertGreater(
                    len(ring_carry_vars),
                    0,
                    f"Could not locate ring carry `[S, {ring_dim_size}, ...]` in FB/FBW body {body_name}",
                )

                # Trace reads and writes on each ring carry variable across `body_direct_lines` (and inlined shard_map calls).
                for r_var in sorted(ring_carry_vars):
                    first_read_line = None
                    first_write_line = None
                    live_ring_versions = {r_var}
                    subtick_write_vars: list[str] = []
                    reads_from_write_count = 0

                    for idx_ln, ln in enumerate(body_direct_lines):
                        lhs = (
                            ln.split("=", 1)[0].strip().lstrip("%") if "=" in ln else ""
                        )
                        rm = read_op_re.search(ln)
                        if rm:
                            ops = [
                                op.strip().lstrip("%") for op in rm.group(1).split(",")
                            ]
                            if ops and ops[0] in live_ring_versions:
                                if first_read_line is None:
                                    first_read_line = idx_ln
                                if (
                                    subtick_write_vars
                                    and ops[0] == subtick_write_vars[-1]
                                ):
                                    reads_from_write_count += 1
                        wm = write_op_re.search(ln)
                        if wm:
                            ops = [
                                op.strip().lstrip("%") for op in wm.group(1).split(",")
                            ]
                            if ops and ops[0] in live_ring_versions:
                                if first_write_line is None:
                                    first_write_line = idx_ln
                                if lhs:
                                    live_ring_versions.add(lhs)
                                    subtick_write_vars.append(lhs)

                    # Also check if ring read/write happened inside a `shard_map` subcomputation called on `r_var`.
                    if first_read_line is None and first_write_line is None:
                        for idx_ln, ln in enumerate(body_direct_lines):
                            if r_var in ln and ("to_apply=" in ln or "calls=" in ln):
                                sub_lines = _collect_called_subcomputations(
                                    comps, body_name, follow_while=False
                                )
                                for s_idx, s_ln in enumerate(sub_lines):
                                    if ring_shape_re.search(s_ln):
                                        if (
                                            first_read_line is None
                                            and read_op_re.search(s_ln)
                                        ):
                                            first_read_line = s_idx
                                        if (
                                            first_write_line is None
                                            and write_op_re.search(s_ln)
                                        ):
                                            first_write_line = s_idx
                                break

                    self.assertIsNotNone(
                        first_read_line,
                        f"No ring read found for {r_var} in FB/FBW body {body_name}",
                    )
                    self.assertIsNotNone(
                        first_write_line,
                        f"No ring write found for {r_var} in FB/FBW body {body_name}",
                    )
                    assert first_read_line is not None and first_write_line is not None
                    self.assertLess(
                        first_read_line,
                        first_write_line,
                        f"False F->B ring serialization in {body_name}: ring write at line {first_write_line} "
                        f"precedes ring read at line {first_read_line}!",
                    )
                    # In a 2-tick body: sub-tick 0 reads `r_var` (0 writes so far), sub-tick 1 reads `dus_0` (1 write so far).
                    # Therefore at most 1 read (`sub-tick 1` reading `dus_0`) may consume the prior sub-tick's write;
                    # sub-tick 0 MUST read `r_var` directly (`first_read_line < first_write_line` guarantees sub-tick 0 is clean,
                    # and `reads_from_write_count <= 1` guarantees sub-tick 1 reads `dus_0` BEFORE `dus_1`!).
                    self.assertLessEqual(
                        reads_from_write_count,
                        1,
                        f"Sub-tick ring read depended on same-subtick ring write in {body_name}!",
                    )
                    checked_fb_ring_order += 1

        self.assertGreater(
            checked_fb_ring_order,
            0,
            "Expected at least one FB/FBW while body to check ring ordering",
        )

        # Assertion 3b: In `zb_v`, adding `W` to `FB` (`FBW` vs `FB`) must add ZERO `all-to-all`/`ragged-all-to-all`
        # and ZERO `collective-permute` ops.
        if config.pipeline_schedule == "zb_v" and fb_a2a_counts and fbw_a2a_counts:
            self.assertEqual(
                max(fbw_a2a_counts),
                max(fb_a2a_counts),
                f"In-schedule W in zb_v added MoE all-to-all collectives: FB={fb_a2a_counts} vs FBW={fbw_a2a_counts}",
            )
            self.assertEqual(
                max(fbw_cp_counts),
                max(fb_cp_counts),
                f"In-schedule W in zb_v added collective-permute ops: FB={fb_cp_counts} vs FBW={fbw_cp_counts}",
            )

    def _audit_standalone_pure_w_hlo(self, config):
        """Audits lowered `jit` of standalone pure-`W` execution (`zbv_ops.w_scope`) on an EP-sharded MoE stage."""
        devices_array = maxtext_utils.create_device_mesh(config)
        mesh = Mesh(devices_array, config.mesh_axes)
        stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, config.shard_mode)
        stage_factory = self._make_stage_factory(config, stage_mesh)
        num_stages = config.ici_pipeline_parallelism
        mb_size = (
            config.micro_batch_size_to_train_on // config.num_pipeline_microbatches
        )
        seq_len = config.max_target_length
        emb_dim = config.emb_dim

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
            pipe = pipeline.create_nnx_pipeline(
                config=config,
                stage_factory=stage_factory,
                mesh=mesh,
                rngs=nnx.Rngs(params=0, dropout=1),
            )
            layers_gd, layers_params, layers_rest = nnx.split(
                pipe.layers, pipeline_utils.is_static_param, ...
            )
            p0 = jax.tree.map(
                lambda v: v.value[0] if isinstance(v, nnx.Variable) else v[0],
                layers_params,
                is_leaf=lambda x: isinstance(x, nnx.Variable),
            )
            r0 = jax.tree.map(
                lambda v: v.value[0] if isinstance(v, nnx.Variable) else v[0],
                layers_rest,
                is_leaf=lambda x: isinstance(x, nnx.Variable),
            )
            p0_tmpl = jax.tree.map(
                lambda v: v.replace(value=v.value[0])
                if isinstance(v, nnx.Variable)
                else v[0],
                layers_params,
                is_leaf=lambda x: isinstance(x, nnx.Variable),
            )
            r0_tmpl = jax.tree.map(
                lambda v: v.replace(value=v.value[0])
                if isinstance(v, nnx.Variable)
                else v[0],
                layers_rest,
                is_leaf=lambda x: isinstance(x, nnx.Variable),
            )

            x_stage = jnp.ones(
                (num_stages, mb_size, seq_len, emb_dim), dtype=config.dtype
            )
            pos_stage = jnp.broadcast_to(
                jnp.arange(seq_len, dtype=jnp.int32), (num_stages, mb_size, seq_len)
            )
            seg_stage = jnp.ones((num_stages, mb_size, seq_len), dtype=jnp.int32)

            def single_stage_call(p_slice, r_slice, x_s, seg_s, pos_s):
                ps = _inject_raw_arrays(
                    jax.tree.map(
                        lambda v: v.replace(value=v.value[0])
                        if isinstance(v, nnx.Variable)
                        else v[0],
                        p0_tmpl,
                        is_leaf=lambda z: isinstance(z, nnx.Variable),
                    ),
                    p_slice,
                )
                rs = _inject_raw_arrays(
                    jax.tree.map(
                        lambda v: v.replace(value=v.value[0])
                        if isinstance(v, nnx.Variable)
                        else v[0],
                        r0_tmpl,
                        is_leaf=lambda z: isinstance(z, nnx.Variable),
                    ),
                    r_slice,
                )
                mod = nnx.merge(layers_gd, ps, rs)
                out = mod(x_s, seg_s, pos_s, True, MODEL_MODE_TRAIN)
                return out[0] if isinstance(out, tuple) else out

            # Record per-stage tape layout via `zbv_ops.record_scope` and build `[num_stages, ...]` zero tapes.
            p_s0 = jax.tree.map(lambda a: a[0], p0)
            r_s0 = jax.tree.map(lambda a: a[0], r0)
            with zbv_ops.record_scope() as records:
                jax.eval_shape(
                    single_stage_call,
                    p_s0,
                    r_s0,
                    x_stage[0],
                    seg_stage[0],
                    pos_stage[0],
                )
            make_slots_sig = inspect.signature(zbv_ops.make_slots)
            make_slots_kwargs = (
                {"mesh": mesh} if "mesh" in make_slots_sig.parameters else {}
            )
            zero_tapes = zbv_ops.make_slots(records, num_stages, **make_slots_kwargs)

            def pure_w_stage(p_placeholder, tapes_in):
                def _w_loss(pp):
                    def _one_stage(p_s, r_s, t_s, x_s, seg_s, pos_s):
                        with zbv_ops.w_scope(t_s):
                            _ = single_stage_call(p_s, r_s, x_s, seg_s, pos_s)
                            return zbv_ops.w_contrib()

                    contribs = jax.vmap(
                        _one_stage, in_axes=(0, 0, 0, 0, 0, 0), spmd_axis_name="stage"
                    )(pp, r0, tapes_in, x_stage, seg_stage, pos_stage)
                    return jnp.sum(contribs)

                return jax.grad(_w_loss)(p_placeholder)

            w_hlo = jax.jit(pure_w_stage).lower(p0, zero_tapes).as_text("hlo")

        comps, entry_name = _parse_hlo_computations(w_hlo)
        all_w_lines = _collect_called_subcomputations(
            comps, entry_name, follow_while=True
        )
        cp_count = sum(
            1
            for ln in all_w_lines
            if re.search(r"\bcollective-permute(?:-start)?\(", ln)
        )
        a2a_count = sum(
            1
            for ln in all_w_lines
            if re.search(r"\b(?:ragged-all-to-all|all-to-all)(?:-start)?\(", ln)
        )
        wgrad_count = sum(
            1 for ln in all_w_lines if re.search(r"\b(?:dot|ragged-dot)\(", ln)
        )

        self.assertEqual(
            cp_count,
            0,
            f"Standalone pure-W HLO must have 0 collective-permute, got {cp_count}",
        )
        self.assertEqual(
            a2a_count,
            0,
            f"Standalone pure-W HLO must have 0 all-to-all/ragged-all-to-all, got {a2a_count}",
        )
        self.assertGreater(
            wgrad_count,
            0,
            "Standalone pure-W HLO must contain weight-gradient dot/ragged-dot ops",
        )

    def test_hlo_structural_invariants(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        # 1. Audit all 3 schedules on S=4, M=16 (PP=4 x EP=2) with Qwen3MoeDecoderLayer (MoE ragged-all-to-all + GQA).
        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            with self.subTest(schedule=sched, S=4, M=16, decoder_block="qwen3_moe"):
                cfg = self._make_config(
                    run_name=f"hlo_qwen3_moe_{sched}",
                    schedule=sched,
                    decoder_block="qwen3_moe",
                    num_stages=4,
                    ep=2,
                    fsdp=1,
                    num_microbatches=16,
                    seq_len=24,
                    emb_dim=64,
                    mlp_dim=128,
                    head_dim=16,
                    dtype="float32",
                    use_qk_norm=True,
                )
                self._audit_pipeline_lowered_hlo(cfg)

        # 2. Audit odd stage count S=3, M=6 on 6 devices.
        for sched in ("1f1b_v", "zb_v"):
            with self.subTest(schedule=sched, S=3, M=6, decoder_block="simple"):
                with _use_device_subset(6):
                    cfg_s3 = self._make_config(
                        run_name=f"hlo_simple_{sched}_s3",
                        schedule=sched,
                        decoder_block="simple",
                        num_stages=3,
                        fsdp=2,
                        num_microbatches=6,
                        seq_len=24,
                        emb_dim=32,
                        mlp_dim=64,
                        head_dim=8,
                        dtype="float32",
                    )
                    self._audit_pipeline_lowered_hlo(cfg_s3)

        # 3. Audit standalone pure-W execution on both DeepSeekMoELayer and Qwen3MoeDecoderLayer (PP=4 x EP=2).
        for block in ("deepseek", "qwen3_moe"):
            with self.subTest(pure_w_block=block):
                cfg_w = self._make_config(
                    run_name=f"pure_w_{block}",
                    schedule="zb_v",
                    decoder_block=block,
                    num_stages=4,
                    ep=2,
                    fsdp=1,
                    num_microbatches=8,
                    seq_len=24,
                    emb_dim=64,
                    mlp_dim=64 if block == "deepseek" else 128,
                    head_dim=16,
                    dtype="float32",
                    routed_bias=(block == "deepseek"),
                    use_qk_norm=(block == "qwen3_moe"),
                )
                self._audit_standalone_pure_w_hlo(cfg_w)

    # -------------------------------------------------------------------------
    # Real TPU Hardware Parity & Megablox Suite
    # -------------------------------------------------------------------------

    @pytest.mark.tpu_only
    def test_tpu_v6e_megablox_parity_and_hlo(self):
        dc = jax.device_count()
        if dc < 4:
            self.skipTest("Requires >= 4 TPU devices")

        # 1. PP=4 x EP=1 Dense (S=4, M in {4, 8, 16}) in fp32 + bf16 + HLO check.
        fsdp_pp4 = dc // 4
        with _use_device_subset(4 * fsdp_pp4):
            for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                for m_val in (4, 8, 16):
                    with self.subTest(tpu_case="pp4_dense", schedule=sched, M=m_val):
                        cfg = self._make_config(
                            run_name=f"tpu_dense_{sched}_m{m_val}",
                            schedule=sched,
                            decoder_block="simple",
                            num_stages=4,
                            ep=1,
                            fsdp=fsdp_pp4,
                            num_microbatches=m_val,
                            seq_len=128,
                            emb_dim=128,
                            mlp_dim=256,
                            head_dim=32,
                            dtype="float32",
                            ag_once=(fsdp_pp4 > 1),
                        )
                        self._run_parity_suite_for_config(
                            cfg, fwd_tol=1e-5, autodiff_tol=1e-5, seq_tol=1e-5
                        )
                        if m_val == 16:
                            self._audit_pipeline_lowered_hlo(cfg)

        # 2. PP=2 x EP=2 Real Megablox (`megablox=True`) on DeepSeekMoELayer & Qwen3MoeDecoderLayer (fp32 + bf16 + HLO).
        fsdp_pp2 = dc // 4
        with _use_device_subset(4 * fsdp_pp2):
            for block in ("deepseek", "qwen3_moe"):
                for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
                    for m_val in (2, 4, 8):
                        with self.subTest(
                            tpu_case=f"pp2_ep2_{block}",
                            schedule=sched,
                            M=m_val,
                            dtype="float32",
                        ):
                            cfg_f32 = self._make_config(
                                run_name=f"tpu_{block}_{sched}_m{m_val}_f32",
                                schedule=sched,
                                decoder_block=block,
                                num_stages=2,
                                ep=2,
                                fsdp=fsdp_pp2,
                                num_microbatches=m_val,
                                seq_len=128,
                                emb_dim=256,
                                mlp_dim=256,
                                head_dim=64,
                                dtype="float32",
                                ag_once=(fsdp_pp2 > 1),
                                routed_bias=(block == "deepseek"),
                                use_qk_norm=(block == "qwen3_moe"),
                                load_balance_loss_weight=0.01,
                                megablox=True,
                            )
                            self._run_parity_suite_for_config(
                                cfg_f32,
                                verify_moe_bias_and_lb=True,
                                fwd_tol=1e-4,
                                autodiff_tol=1e-5,
                                seq_tol=1e-4,
                            )
                            if m_val == 8 and sched == "zb_v":
                                self._audit_pipeline_lowered_hlo(cfg_f32)
                                self._audit_standalone_pure_w_hlo(cfg_f32)

                    with self.subTest(
                        tpu_case=f"pp2_ep2_{block}", schedule=sched, dtype="bfloat16"
                    ):
                        cfg_bf16 = self._make_config(
                            run_name=f"tpu_{block}_{sched}_bf16",
                            schedule=sched,
                            decoder_block=block,
                            num_stages=2,
                            ep=2,
                            fsdp=fsdp_pp2,
                            num_microbatches=4,
                            seq_len=128,
                            emb_dim=256,
                            mlp_dim=256,
                            head_dim=64,
                            dtype="bfloat16",
                            ag_once=(fsdp_pp2 > 1),
                            routed_bias=(block == "deepseek"),
                            use_qk_norm=(block == "qwen3_moe"),
                            load_balance_loss_weight=0.01,
                            megablox=True,
                        )
                        self._run_parity_suite_for_config(
                            cfg_bf16,
                            check_forward_only_vs_seq=False,
                            check_vs_autodiff_fwd_v=False,
                            check_vs_sequential=True,
                            seq_tol=1e-2,
                        )


if __name__ == "__main__":
    unittest.main()
