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

"""End-to-end multi-step `train_step` parity tests comparing `gpipe` (`R=2`), `1f1b_v`, `zb_v`, and `dualpipe_v`."""

import json
import math
import os
import tempfile
import unittest

import jax
from jax.interpreters import mlir
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_base_output_directory
from tests.utils.test_helpers import get_test_config_path
from tests.utils.test_helpers import get_test_dataset_path

pytestmark = [pytest.mark.integration_test]

ALL_SCHEDULES = ("gpipe", "1f1b_v", "zb_v", "dualpipe_v")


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


class VPipelineTrainTest(unittest.TestCase):
    """Verifies Step-0 loss/grad_norm parity and multi-step convergence across GPipe Circular and V schedules."""

    base_output_directory = get_test_base_output_directory()
    dataset_path = get_test_dataset_path()

    def _run_schedule(
        self, run_name: str, schedule: str, steps: int, extra_args: list[str]
    ) -> list[dict]:
        hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_file = os.path.join(tmp_dir, "metrics.jsonl")
            out_dir = os.path.join(tmp_dir, "out")
            args = [
                None,
                get_test_config_path(),
                f"base_output_directory={out_dir}",
                f"run_name={run_name}_{schedule}",
                f"dataset_path={self.dataset_path}",
                f"metrics_file={metrics_file}",
                f"hardware={hardware}",
                f"pipeline_schedule={schedule}",
                f"steps={steps}",
                "dataset_type=synthetic",
                "init_weights_seed=42",
                "enable_checkpointing=False",
                "enable_goodput_recording=False",
                "log_step_diagnostics=True",
                "scan_layers=False",
                "scan_layers_per_stage=False",
                "num_layers_per_pipeline_stage=1",
                "num_pipeline_repeats=2",
                "set_remat_policy_on_pipeline_iterations=True",
                "remat_policy=full",
                "mtp_num_layers=0",
                rf"tokenizer_path={os.path.join(MAXTEXT_ASSETS_ROOT, 'tokenizers', 'tokenizer.llama2')}",
            ] + list(extra_args)
            train_main(args)
            with open(metrics_file, "rt", encoding="utf8") as f:
                records = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(
            len(records),
            steps,
            f"Expected {steps} step records for {schedule}, got {len(records)}",
        )
        for step_idx, rec in enumerate(records):
            for key in (
                "learning/loss",
                "learning/grad_norm",
                "learning/raw_grad_norm",
                "learning/param_norm",
            ):
                val = float(rec[key])
                self.assertTrue(
                    math.isfinite(val),
                    f"Non-finite {key}={val} at step {step_idx} for schedule={schedule}",
                )
        return records

    def _assert_schedule_curves_match(
        self,
        results: dict[str, list[dict]],
        *,
        step0_rtol: float,
        step0_atol: float,
        step1_rtol: float,
        curve_rtol: float,
        curve_atol: float = 1e-4,
        expect_lb_loss: bool = False,
        expect_routed_bias: bool = False,
    ):
        gpipe_recs = results["gpipe"]
        gpipe_losses = np.array(
            [float(r["learning/loss"]) for r in gpipe_recs], dtype=np.float64
        )

        for sched in ("1f1b_v", "zb_v", "dualpipe_v"):
            v_recs = results[sched]
            v_losses = np.array(
                [float(r["learning/loss"]) for r in v_recs], dtype=np.float64
            )

            # 1. Step-0 loss, grad_norm, raw_grad_norm, and param_norm parity from identical `init_weights_seed`.
            for metric_key in (
                "learning/loss",
                "learning/lm_loss",
                "learning/grad_norm",
                "learning/raw_grad_norm",
                "learning/param_norm",
            ):
                np.testing.assert_allclose(
                    float(v_recs[0][metric_key]),
                    float(gpipe_recs[0][metric_key]),
                    rtol=step0_rtol,
                    atol=step0_atol,
                    err_msg=f"Step-0 {metric_key} mismatch between {sched} and gpipe",
                )

            if expect_lb_loss:
                self.assertGreater(
                    float(v_recs[0]["learning/moe_lb_loss"]),
                    0.0,
                    f"Expected positive moe_lb_loss on {sched}",
                )
                np.testing.assert_allclose(
                    float(v_recs[0]["learning/moe_lb_loss"]),
                    float(gpipe_recs[0]["learning/moe_lb_loss"]),
                    rtol=step0_rtol,
                    atol=step0_atol,
                    err_msg=f"Step-0 moe_lb_loss mismatch between {sched} and gpipe",
                )

            if expect_routed_bias:
                self.assertGreater(
                    float(v_recs[0]["diag/moe_bias_update_nonzero"]),
                    0.0,
                    f"Expected non-zero routed bias updates on {sched}",
                )
                np.testing.assert_allclose(
                    float(v_recs[0]["diag/moe_bias_checksum"]),
                    float(gpipe_recs[0]["diag/moe_bias_checksum"]),
                    rtol=step0_rtol,
                    atol=1e-5,
                    err_msg=f"Step-0 routed bias checksum mismatch between {sched} and gpipe",
                )

            # 2. Step-1 loss parity gate and full multi-step curve tracking without divergence.
            if len(v_losses) > 1:
                np.testing.assert_allclose(
                    v_losses[1],
                    gpipe_losses[1],
                    rtol=step1_rtol,
                    atol=curve_atol,
                    err_msg=f"Step-1 loss mismatch between {sched} and gpipe",
                )
            np.testing.assert_allclose(
                v_losses,
                gpipe_losses,
                rtol=curve_rtol,
                atol=curve_atol,
                err_msg=f"Multi-step loss curve diverged between {sched} and gpipe: {v_losses} vs {gpipe_losses}",
            )

    # -------------------------------------------------------------------------
    # CPU 8-Device Multi-Step `train_step` Parity Suite
    # -------------------------------------------------------------------------

    def test_cpu_dense_multi_step_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        extra_args = [
            "decoder_block=simple",
            "dtype=float32",
            "weight_dtype=float32",
            "matmul_precision=highest",
            "attention=dot_product",
            "base_emb_dim=32",
            "base_mlp_dim=64",
            "base_num_query_heads=4",
            "base_num_kv_heads=4",
            "head_dim=8",
            "vocab_size=64",
            "max_target_length=32",
            "base_num_decoder_layers=8",
            "ici_pipeline_parallelism=4",
            "ici_fsdp_parallelism=2",
            "allow_split_physical_axes=True",
            "num_pipeline_microbatches=8",
            "per_device_batch_size=2",
            "eval_per_device_batch_size=2",
            "pipeline_fsdp_ag_once=True",
            "enable_dropout=False",
        ]
        results = {
            sched: self._run_schedule(
                "cpu_dense_vtrain", sched, steps=5, extra_args=extra_args
            )
            for sched in ALL_SCHEDULES
        }
        self._assert_schedule_curves_match(
            results,
            step0_rtol=1e-5,
            step0_atol=1e-5,
            step1_rtol=1e-4,
            curve_rtol=5e-4,
        )

    def test_cpu_deepseek_moe_multi_step_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        # Tests 1 pre-pipeline dense layer + 4 pipelined DeepSeekMoE layers (`R=2, S=2`) with routed_bias + lb_loss.
        extra_args = [
            "model_name=deepseek3-tiny",
            "override_model_config=True",
            "dtype=float32",
            "weight_dtype=float32",
            "matmul_precision=highest",
            "attention=dot_product",
            "base_emb_dim=64",
            "base_mlp_dim=64",
            "base_moe_mlp_dim=64",
            "vocab_size=128",
            "max_target_length=32",
            "first_num_dense_layers=1",
            "base_num_decoder_layers=5",
            "pipeline_parallel_layers=4",
            "num_experts=4",
            "num_experts_per_tok=2",
            "shared_experts=1",
            "routed_bias=True",
            "routed_bias_update_rate=0.001",
            "routed_score_func=softmax",
            "load_balance_loss_weight=0.01",
            "sparse_matmul=True",
            "megablox=False",
            "capacity_factor=-1",
            "ici_pipeline_parallelism=2",
            "ici_expert_parallelism=2",
            "ici_fsdp_parallelism=2",
            "allow_split_physical_axes=True",
            "num_pipeline_microbatches=4",
            "per_device_batch_size=2",
            "eval_per_device_batch_size=2",
            "pipeline_fsdp_ag_once=True",
            "enable_dropout=False",
        ]
        results = {
            sched: self._run_schedule(
                "cpu_ds_vtrain", sched, steps=4, extra_args=extra_args
            )
            for sched in ALL_SCHEDULES
        }
        self._assert_schedule_curves_match(
            results,
            step0_rtol=1e-4,
            step0_atol=1e-5,
            step1_rtol=5e-4,
            curve_rtol=2e-3,
            expect_lb_loss=True,
            expect_routed_bias=True,
        )

    def test_cpu_qwen3_moe_multi_step_parity(self):
        if jax.device_count() < 8:
            self.skipTest("Requires 8 CPU devices")

        extra_args = [
            "decoder_block=qwen3_moe",
            "dtype=float32",
            "weight_dtype=float32",
            "matmul_precision=highest",
            "attention=dot_product",
            "base_emb_dim=64",
            "base_mlp_dim=128",
            "base_moe_mlp_dim=128",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "head_dim=16",
            "vocab_size=128",
            "use_qk_norm=True",
            "num_experts=4",
            "num_experts_per_tok=2",
            "norm_topk_prob=True",
            "load_balance_loss_weight=0.01",
            "sparse_matmul=True",
            "megablox=False",
            "capacity_factor=-1",
            "max_target_length=32",
            "base_num_decoder_layers=8",
            "ici_pipeline_parallelism=4",
            "ici_expert_parallelism=2",
            "ici_fsdp_parallelism=1",
            "allow_split_physical_axes=True",
            "num_pipeline_microbatches=8",
            "per_device_batch_size=2",
            "eval_per_device_batch_size=2",
            "enable_dropout=False",
        ]
        results = {
            sched: self._run_schedule(
                "cpu_qwen3_vtrain", sched, steps=4, extra_args=extra_args
            )
            for sched in ALL_SCHEDULES
        }
        self._assert_schedule_curves_match(
            results,
            step0_rtol=1e-4,
            step0_atol=1e-5,
            step1_rtol=5e-4,
            curve_rtol=2e-3,
            expect_lb_loss=True,
            expect_routed_bias=False,
        )

    # -------------------------------------------------------------------------
    # Real TPU Hardware 30-Step Training Parity Suite
    # -------------------------------------------------------------------------

    @pytest.mark.tpu_only
    def test_tpu_deepseek3_tiny_30_steps_parity(self):
        dc = jax.device_count()
        if dc < 4:
            self.skipTest("Requires >= 4 TPU devices")
        fsdp = max(1, dc // 4)

        extra_args = [
            "model_name=deepseek3-tiny",
            "override_model_config=True",
            "dtype=bfloat16",
            "weight_dtype=float32",
            "base_emb_dim=256",
            "base_mlp_dim=256",
            "base_moe_mlp_dim=256",
            "vocab_size=256",
            "max_target_length=128",
            "first_num_dense_layers=1",
            "base_num_decoder_layers=5",
            "pipeline_parallel_layers=4",
            "num_experts=4",
            "num_experts_per_tok=2",
            "shared_experts=1",
            "routed_bias=True",
            "routed_bias_update_rate=0.001",
            "routed_score_func=softmax",
            "load_balance_loss_weight=0.01",
            "sparse_matmul=True",
            "megablox=True",
            "capacity_factor=-1",
            "ici_pipeline_parallelism=2",
            "ici_expert_parallelism=2",
            f"ici_fsdp_parallelism={fsdp}",
            "allow_split_physical_axes=True",
            "num_pipeline_microbatches=4",
            "per_device_batch_size=2",
            "eval_per_device_batch_size=2",
            f"pipeline_fsdp_ag_once={fsdp > 1}",
            "enable_dropout=False",
        ]
        results = {
            sched: self._run_schedule(
                "tpu_ds_30step", sched, steps=30, extra_args=extra_args
            )
            for sched in ALL_SCHEDULES
        }
        self._assert_schedule_curves_match(
            results,
            step0_rtol=1e-3,
            step0_atol=1e-3,
            step1_rtol=1e-3,
            curve_rtol=2.5e-2,
            curve_atol=5e-3,
            expect_lb_loss=True,
            expect_routed_bias=True,
        )

    @pytest.mark.tpu_only
    def test_tpu_qwen3_moe_tiny_30_steps_parity(self):
        dc = jax.device_count()
        if dc < 4:
            self.skipTest("Requires >= 4 TPU devices")
        fsdp = max(1, dc // 4)

        extra_args = [
            "decoder_block=qwen3_moe",
            "dtype=bfloat16",
            "weight_dtype=float32",
            "base_emb_dim=256",
            "base_mlp_dim=256",
            "base_moe_mlp_dim=256",
            "base_num_query_heads=4",
            "base_num_kv_heads=2",
            "head_dim=64",
            "vocab_size=256",
            "use_qk_norm=True",
            "num_experts=4",
            "num_experts_per_tok=2",
            "norm_topk_prob=True",
            "load_balance_loss_weight=0.01",
            "sparse_matmul=True",
            "megablox=True",
            "capacity_factor=-1",
            "max_target_length=128",
            "base_num_decoder_layers=4",
            "ici_pipeline_parallelism=2",
            "ici_expert_parallelism=2",
            f"ici_fsdp_parallelism={fsdp}",
            "allow_split_physical_axes=True",
            "num_pipeline_microbatches=4",
            "per_device_batch_size=2",
            "eval_per_device_batch_size=2",
            f"pipeline_fsdp_ag_once={fsdp > 1}",
            "enable_dropout=False",
        ]
        results = {
            sched: self._run_schedule(
                "tpu_qwen3_30step", sched, steps=30, extra_args=extra_args
            )
            for sched in ALL_SCHEDULES
        }
        self._assert_schedule_curves_match(
            results,
            step0_rtol=1e-3,
            step0_atol=1e-3,
            step1_rtol=1e-3,
            curve_rtol=2.5e-2,
            curve_atol=5e-3,
            expect_lb_loss=True,
            expect_routed_bias=False,
        )


if __name__ == "__main__":
    unittest.main()
