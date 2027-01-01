# Copyright 2023–2027 Google LLC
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

"""Single-host integration test for the constant-global-batch elastic modes (`constant_padded`, `constant_grad_accum`).

A replica resize cannot be exercised on one host (it needs Pathways), but its batch arithmetic can:
`elastic_simulate_job_devices` sizes the logical global batch for a larger job and plans and pads the physical batch
for the devices present, exactly as after a resize. The same logical batch is then trained with every factoring the
planner can produce, and all of them must agree:

*   `constant_padded` with the legacy `elastic_max_per_device_batch_size=-1`: a wider per-device batch, same
    accumulation steps;
*   `constant_padded` with `elastic_max_per_device_batch_size=per_device_batch_size`: same per-device batch, more
    accumulation steps;
*   `constant_padded` with a looser bound: whatever pads least;
*   `constant_grad_accum`: same per-device batch, more accumulation steps, with no bound flag at all.

Because the padded rows carry no tokens, `learning/total_weights` must be identical across the runs, and the loss and
gradient norm must agree to floating-point tolerance.
"""

import json
import os
import pathlib
import random
import string
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.kernels.attention import tokamax_gdn
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_base_output_directory, get_test_config_path

# PyPI tokamax==0.0.18 exports `kimi_delta_attention` (since 0.0.17) but does not yet export `gated_delta_net`;
# match `tests/unit/tokamax_gdn_test.py` so OSS environments on 0.0.18 skip only the Tokamax GDN case.
try:
  tokamax_gdn._tokamax_gdn_op()  # pylint: disable=protected-access
  _HAS_TOKAMAX_GDN = True
except ImportError:
  _HAS_TOKAMAX_GDN = False

_STEPS = 3
_SEQ_LEN = 64

# Shared Qwen3-Next hybrid GDN + full-attention + MoE configuration (3 GDN + 1 full-attention layers).
# Use float32 so recurrent GDN backward matmul rounding across batch shapes stays well within rtol=1e-2.
_QWEN3_NEXT_GDN_ARGS = (
    "decoder_block=qwen3_next",
    "base_num_decoder_layers=4",
    "inhomogeneous_layer_cycle_interval=4",
    "base_moe_mlp_dim=256",
    "num_experts=4",
    "num_experts_per_tok=2",
    "load_balance_loss_weight=0.01",
    "sparse_matmul=false",
    "megablox=false",
    "gdn_num_key_heads=4",
    "gdn_num_value_heads=8",
    "gdn_key_head_dim=16",
    "gdn_value_head_dim=16",
    "gdn_conv_kernel_dim=4",
    "gdn_chunk_size=64",
    "use_qk_norm_in_gdn=true",
    "dtype=float32",
    "matmul_precision=highest",
)


def _suffix():
  """A random suffix that keeps the metrics files of repeated runs apart."""
  return "".join(random.choice(string.ascii_letters) for _ in range(8))


class ElasticConstantPaddedTest(parameterized.TestCase):
  """Trains the same logical batch under every constant-global-batch factoring and compares the metrics."""

  def _base_train_args(self, name, extra_args, metrics_file=""):
    """Builds the shared tiny-model CLI arguments for `pyconfig.initialize` and `train_main`."""
    return [
        None,
        get_test_config_path(),
        f"base_output_directory={get_test_base_output_directory()}",
        f"run_name={name}",
        f"metrics_file={metrics_file}",
        "dataset_type=synthetic",
        "packing=false",
        "gradient_clipping_threshold=0",
        "enable_checkpointing=False",
        "enable_goodput_recording=False",
        "decoder_block=simple",
        "base_emb_dim=256",
        "base_mlp_dim=256",
        "base_num_query_heads=4",
        "base_num_kv_heads=4",
        "head_dim=64",
        "vocab_size=256",
        "base_num_decoder_layers=2",
        f"max_target_length={_SEQ_LEN}",
        rf"tokenizer_path={os.path.join(MAXTEXT_ASSETS_ROOT, 'tokenizers', 'tokenizer.llama2')}",
        f"steps={_STEPS}",
        *extra_args,
    ]

  def _run(self, name, extra_args):
    """Trains `_STEPS` steps of a tiny model and returns its per-step metrics keyed by step."""
    metrics_file = os.path.join(tempfile.gettempdir(), f"{name}_{_suffix()}.txt")
    self.addCleanup(pathlib.Path(metrics_file).unlink, missing_ok=True)
    train_main(self._base_train_args(name, extra_args, metrics_file=metrics_file))
    with open(metrics_file, "rt", encoding="utf8") as metrics:
      rows = [json.loads(line) for line in metrics if line.strip()]
    return {int(row["step"]): row for row in rows if "step" in row}

  @pytest.mark.integration_test
  @pytest.mark.tpu_only
  def test_every_factoring_trains_the_same_logical_batch(self):
    """Every factoring of the padded batch trains on the same real tokens and matches the legacy run's metrics."""
    self._compare_factorings("padded", train_modes=("legacy", "fixed_b", "bounded", "grad_accum"))

  @parameterized.named_parameters(
      ("dense", "padded_moe_dense", ("sparse_matmul=false", "megablox=false")),
      (
          "dense_capacity",
          "padded_moe_capacity",
          ("sparse_matmul=false", "megablox=false", "capacity_factor=1.25"),
      ),
      ("sparse", "padded_moe_sparse", ("sparse_matmul=true", "megablox=true")),
  )
  @pytest.mark.integration_test
  @pytest.mark.tpu_only
  def test_every_factoring_trains_the_same_logical_batch_moe(self, prefix, path_args):
    """MoE: the padded rows stay out of routing, capacity, the aux loss and the routed-bias update (`token_mask`)."""
    moe_args = [
        "decoder_block=mixtral",
        "base_moe_mlp_dim=256",
        "num_experts=4",
        "num_experts_per_tok=2",
        "load_balance_loss_weight=0.01",
    ]
    # Train the two distinct physical factorings (B'=5, K'=1 via "legacy" and B'=3, K'=2 via "grad_accum")
    # and config-verify that "bounded" and "fixed_b" resolve to those exact same (B', K') plans
    # (all 4 modes are trained end-to-end in `test_every_factoring_trains_the_same_logical_batch`).
    self._compare_factorings(prefix, moe_args + list(path_args), train_modes=("legacy", "grad_accum"))

  @parameterized.named_parameters(
      (
          "gdn_jax_unpacked",
          "padded_gdn_jax_unpacked",
          (*_QWEN3_NEXT_GDN_ARGS, "use_tokamax_gdn=false", "packing=false"),
      ),
      (
          "gdn_jax_packed",
          "padded_gdn_jax_packed",
          (*_QWEN3_NEXT_GDN_ARGS, "use_tokamax_gdn=false", "packing=true", "max_segments_per_seq=4"),
      ),
      (
          "gdn_tokamax_packed",
          "padded_gdn_tokamax_packed",
          (*_QWEN3_NEXT_GDN_ARGS, "use_tokamax_gdn=true", "packing=true", "max_segments_per_seq=4"),
      ),
      (
          "swa_packed",
          "padded_swa_packed",
          (
              "model_name=gemma3-4b",
              "override_model_config=true",
              "decoder_block=gemma3",
              "base_emb_dim=256",
              "base_mlp_dim=256",
              "base_num_query_heads=4",
              "base_num_kv_heads=4",
              "head_dim=64",
              "vocab_size=256",
              "base_num_decoder_layers=6",
              "sliding_window_size=16",
              "attention=flash",
              "packing=true",
              "max_segments_per_seq=4",
          ),
      ),
      (
          "kda_tokamax_packed",
          "padded_kda_tokamax_packed",
          (
              "decoder_block=kimi_linear",
              "base_num_decoder_layers=2",
              "first_num_dense_layers=2",
              "full_attn_layers=[1]",
              "attention_type=mla",
              "num_experts=1",
              "qk_nope_head_dim=32",
              "qk_rope_head_dim=32",
              "v_head_dim=64",
              "q_lora_rank=64",
              "kv_lora_rank=64",
              "kda_kernel=tokamax",
              "kda_max_num_segments=4",
              "max_segments_per_seq=4",
              "packing=true",
              # Use float32 so recurrent KDA backward matmul rounding across batch shapes stays within rtol=1e-2.
              "dtype=float32",
              "matmul_precision=highest",
          ),
      ),
  )
  @pytest.mark.integration_test
  @pytest.mark.tpu_only
  @pytest.mark.scheduled_only
  def test_every_factoring_trains_the_same_logical_batch_hybrid(self, prefix, model_args):
    """Hybrid GDN, SWA, and KDA layers stay finite and match metrics across constant-GBS padded factorings."""
    if "use_tokamax_gdn=true" in model_args and not _HAS_TOKAMAX_GDN:
      self.skipTest("tokamax.ops.gated_delta_net is not available in this tokamax build.")
    # Use 128 tokens so TPU Splash Attention (`block_kv` multiple of 128) runs on `swa_packed` and chunk-size-64
    # GDN/KDA kernels exercise multi-chunk recurrent state carry and cross-chunk packed-segment resets.
    self._compare_factorings(prefix, ["max_target_length=128", *model_args], train_modes=("legacy", "grad_accum"))

  def _compare_factorings(self, prefix, model_args=(), train_modes=("legacy", "fixed_b", "bounded", "grad_accum")):
    """Trains the requested factorings of the simulated resize and verifies planner equivalence for all 4 modes."""
    live_devices = len(jax.devices())
    # Pretend a job of 1.5x the present devices with per-device batch 3: the logical batch is 4.5 * live_devices
    # rows, which no factoring on the live devices covers exactly, so every run below pads. With 4 devices: 18
    # logical rows.
    job_devices = live_devices * 3 // 2
    shared = [
        *model_args,
        f"elastic_simulate_job_devices={job_devices}",
        "per_device_batch_size=3",
        "gradient_accumulation_steps=1",
    ]
    padded = shared + ["elastic_global_batch_size_mode=constant_padded"]
    logical_rows = 3 * job_devices
    mode_args = {
        # B' = ceil(4.5) = 5, K' = 1: physical 5 * live_devices rows (20 with 4 devices, 2 padded).
        "legacy": padded + ["elastic_max_per_device_batch_size=-1"],
        # B' = 3, K' = 2: physical 6 * live_devices rows (24, 6 padded); the per-device batch is unchanged.
        "fixed_b": padded + ["elastic_max_per_device_batch_size=3"],
        # Least padding within [3, 8] is B' = 5, K' = 1 again, found by the search rather than the legacy rule.
        "bounded": padded + ["elastic_max_per_device_batch_size=8"],
        # The recommended mode: B' = 3, K' = 2 like "fixed_b", with no bound flag.
        "grad_accum": shared + ["elastic_global_batch_size_mode=constant_grad_accum"],
    }
    seq_len = _SEQ_LEN
    if set(train_modes) != set(mode_args):
      # Verify the untrained alias modes resolve to identical batch-planner dimensions.
      resolved = {}
      for mode_name, extra in mode_args.items():
        cfg = pyconfig.initialize(self._base_train_args(f"{prefix}_{mode_name}_cfg", extra))
        seq_len = cfg.max_target_length
        resolved[mode_name] = (
            cfg.per_device_batch_size,
            cfg.gradient_accumulation_steps,
            cfg.global_batch_size_to_train_on,
            cfg.logical_global_batch_size_to_train_on,
        )
      self.assertEqual(resolved["bounded"], resolved["legacy"])
      self.assertEqual(resolved["fixed_b"], resolved["grad_accum"])

    runs = {mode_name: self._run(f"{prefix}_{mode_name}", mode_args[mode_name]) for mode_name in train_modes}
    reference = runs["legacy"]
    for step in range(_STEPS):
      for name, run in runs.items():
        with self.subTest(step=step, run=name):
          self.assertEqual(float(run[step]["learning/total_weights"]), float(logical_rows * seq_len))
          np.testing.assert_allclose(run[step]["learning/loss"], reference[step]["learning/loss"], rtol=1e-2)
          np.testing.assert_allclose(run[step]["learning/grad_norm"], reference[step]["learning/grad_norm"], rtol=1e-2)
          if "learning/moe_lb_loss" in reference[step]:
            # The aux loss is a per-sequence statistic averaged over the real rows only, so it must not scale with
            # the number of padded rows. The factorings pad a different number of tail rows (2 or 6 with 4 devices),
            # so on the sparse path (loss formed inside the shard_map) this also checks the cross-shard reduction of
            # the masked loss: the runs then agree on the same 18-row mean (identical at step 0 on v6e-4, within
            # 3e-4 after the drift of the training steps), whereas a per-shard statistic (shards with 3 / 5 and
            # 0 / 6 real rows) would differ by several percent.
            np.testing.assert_allclose(
                run[step]["learning/moe_lb_loss"], reference[step]["learning/moe_lb_loss"], rtol=1e-3
            )


if __name__ == "__main__":
  absltest.main()
