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

"""Unit and end-to-end CPU tests for the m3 vs. legacy performance parity harness."""

import dataclasses
import json
import math
import os
import pathlib

from absl.testing import absltest
import jax
import jax.numpy as jnp

from maxtext.m3.train import perf_parity
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_config_path

# A few checked-in C4 documents, read by Grain.
_C4_ARRAYRECORD = str(
    pathlib.Path(__file__).resolve().parents[3]
    / "tests/assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-00000-of-00008"
)
_LOCAL_GRAIN_DATA = {
    "dataset_type": "grain",
    "grain_train_files": _C4_ARRAYRECORD,
    # No worker processes: keeps the loader in this process.
    "grain_worker_count": "0",
    # MaxText's default tokenizer and vocabulary (base.yml) instead of Qwen3's: 32k instead of 152k token ids keeps the
    # tiny model's logits small, and every token id still has an embedding.
    "tokenizer_type": "sentencepiece",
    "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.llama2"),
    "vocab_size": "32000",
}


def _tiny_qwen3_argv(output_dir: str, **overrides: str) -> list[str]:
  """Builds a tiny 2-layer qwen3-0.6b argv suitable for fast 4-device CPU tests."""
  args = {
      "model_name": "qwen3-0.6b",
      "override_model_config": "true",
      "base_num_decoder_layers": "2",
      "base_emb_dim": "64",
      "base_mlp_dim": "128",
      "base_num_query_heads": "4",
      "base_num_kv_heads": "2",
      "head_dim": "16",
      "vocab_size": "256",
      "per_device_batch_size": "2",
      "max_target_length": "32",
      "ici_fsdp_parallelism": str(len(jax.devices())),
      "scan_layers": "true",
      "base_output_directory": output_dir,
      "run_name": "perf_parity_test",
  }
  args.update({k: str(v) for k, v in overrides.items()})
  return ["perf_parity_test", get_test_config_path()] + [f"{k}={v}" for k, v in args.items()]


def _make_result(
    label: str,
    *,
    num_params: int = 1000,
    tok_s: float | None = 1000.0,
    step_s: float | None = 0.01,
    compiled_total: int = 100 * 1024**2,
    compiled_peak: int | None = 120 * 1024**2,
    last_loss: float | None = 5.0,
    model_class: str = "TestModel",
    real_data: perf_parity.RealDataStepMetrics | None = None,
) -> perf_parity.BackendResult:
  """Constructs a synthetic BackendResult for unit-testing gate evaluation and formatting."""
  return perf_parity.BackendResult(
      label=label,
      driver="train",
      model_name="qwen3-0.6b",
      model_class=model_class,
      num_devices=4,
      platform="cpu",
      num_params=num_params,
      compile_time_s=1.0,
      compiled_memory=perf_parity.CompiledMemoryStats(
          argument_bytes=compiled_total // 2,
          output_bytes=compiled_total // 2,
          temp_bytes=compiled_total // 2,
          alias_bytes=compiled_total // 2,
          host_temp_bytes=0,
          compiled_peak_bytes=compiled_peak,
      ),
      hlo_collectives=perf_parity.HloCollectives(all_gather=4, reduce_scatter=2, all_reduce=1, all_to_all=0),
      warmup_steps=1,
      measure_steps=3 if tok_s is not None else 0,
      mean_step_time_s=step_s,
      median_step_time_s=step_s,
      tokens_per_sec_per_device=tok_s,
      tflops_per_sec_per_device=10.0 if tok_s is not None else None,
      mfu=0.5 if tok_s is not None else None,
      first_loss=last_loss,
      last_loss=last_loss,
      real_data=real_data,
  )


class PerfParityUnitTest(absltest.TestCase):
  """Tests argument rewriting, HLO parsing, gate evaluation, and report formatting."""

  def test_override_argv_replaces_existing_keys_and_preserves_others(self):
    base = [
        "prog",
        "base.yml",
        "model_name=qwen3-0.6b",
        "use_m3_model=false",
        "eval_interval=10",
        "scan_layers=true",
    ]
    out = perf_parity.override_argv(base, {"use_m3_model": "true", "eval_interval": "0"})
    self.assertEqual(
        out,
        [
            "prog",
            "base.yml",
            "model_name=qwen3-0.6b",
            "scan_layers=true",
            "use_m3_model=true",
            "eval_interval=0",
        ],
    )

  def test_override_argv_rejects_missing_config_path(self):
    with self.assertRaisesRegex(ValueError, "Expected at least a program name and config YAML path"):
      perf_parity.override_argv(["prog"], {"use_m3_model": "true"})

  def test_count_hlo_collectives_handles_sync_and_async_without_double_counting_done(self):
    hlo = """
      %ag0 = bf16[4,64] all-gather(bf16[1,64] %p0), dimensions={0}
      %ag1 = (bf16[1,64], bf16[4,64]) all-gather-start(bf16[1,64] %p1), dimensions={0}
      %ag1.done = bf16[4,64] all-gather-done((bf16[1,64], bf16[4,64]) %ag1)
      %rs0 = bf16[1,64] reduce-scatter(bf16[4,64] %g0), to_apply=%add
      %rs1 = (bf16[4,64], bf16[1,64]) reduce-scatter-start(bf16[4,64] %g1), to_apply=%add
      %rs1.done = bf16[1,64] reduce-scatter-done((bf16[4,64], bf16[1,64]) %rs1)
      %ar0 = f32[] all-reduce(f32[] %loss), to_apply=%add
      %a2a0 = (bf16[4,8], bf16[4,8]) all-to-all-start(bf16[4,8] %tok)
      %a2a0.done = bf16[4,8] all-to-all-done((bf16[4,8], bf16[4,8]) %a2a0)
    """
    counts = perf_parity.count_hlo_collectives(hlo)
    self.assertEqual(counts, perf_parity.HloCollectives(all_gather=2, reduce_scatter=2, all_reduce=1, all_to_all=1))
    self.assertEqual(counts.total, 6)

  def test_evaluate_parity_passes_at_thresholds_and_fails_on_regressions(self):
    legacy = _make_result("legacy", tok_s=1000.0, compiled_peak=100 * 1024**2)
    m3_ok = _make_result("m3", tok_s=980.0, compiled_peak=102 * 1024**2)
    report_ok = perf_parity.evaluate_parity(legacy, m3_ok)
    self.assertTrue(report_ok.passed, perf_parity.format_report(report_ok))
    self.assertAlmostEqual(report_ok.throughput_ratio, 0.98)
    self.assertAlmostEqual(report_ok.hbm_ratio, 1.02)
    self.assertEqual(report_ok.hbm_metric_name, "compiled_peak_hbm")

    m3_slow = _make_result("m3", tok_s=950.0, compiled_peak=100 * 1024**2)
    report_slow = perf_parity.evaluate_parity(legacy, m3_slow)
    self.assertFalse(report_slow.passed)
    by_name = {o.name: o.passed for o in report_slow.outcomes}
    self.assertFalse(by_name["throughput"])
    self.assertTrue(by_name["hbm"])

    m3_bloated = _make_result("m3", tok_s=1000.0, compiled_peak=105 * 1024**2)
    report_bloated = perf_parity.evaluate_parity(legacy, m3_bloated)
    self.assertFalse(report_bloated.passed)
    self.assertFalse({o.name: o.passed for o in report_bloated.outcomes}["hbm"])

    m3_nan = _make_result("m3", num_params=999, last_loss=float("nan"))
    report_nan = perf_parity.evaluate_parity(legacy, m3_nan)
    by_name_nan = {o.name: o.passed for o in report_nan.outcomes}
    self.assertFalse(by_name_nan["param_count"])
    self.assertFalse(by_name_nan["finite_loss"])

  def test_hbm_gate_omitted_when_compiled_memory_missing(self):
    legacy = dataclasses.replace(_make_result("legacy"), compiled_memory=None)
    m3 = dataclasses.replace(_make_result("m3"), compiled_memory=None)
    report = perf_parity.evaluate_parity(legacy, m3)
    self.assertIsNone(report.hbm_metric_name)
    self.assertIsNone(report.hbm_ratio)
    self.assertNotIn("hbm", {o.name for o in report.outcomes})
    self.assertTrue(report.passed)

  def test_hbm_gate_ignores_partial_compiled_peak_smaller_than_temp(self):
    """CPU XLA reports peak_memory_in_bytes < temp_bytes; gate must use total_estimated_bytes."""
    legacy = _make_result("legacy", compiled_total=100 * 1024**2, compiled_peak=10 * 1024**2)
    m3 = _make_result("m3", compiled_total=175 * 1024**2, compiled_peak=10 * 1024**2)
    report = perf_parity.evaluate_parity(legacy, m3)
    self.assertEqual(report.hbm_metric_name, "compiled_total_hbm")
    self.assertAlmostEqual(report.hbm_ratio, 1.75)
    self.assertFalse({o.name: o.passed for o in report.outcomes}["hbm"])

  def test_format_report_and_write_json_round_trip(self):
    report = perf_parity.evaluate_parity(
        _make_result("legacy", model_class="Transformer"), _make_result("m3", model_class="Qwen3Model")
    )
    text = perf_parity.format_report(report)
    self.assertIn("Throughput (tok/s/dev)", text)
    self.assertRegex(text, r"Model class\s+Transformer\s+Qwen3Model")
    self.assertIn("Gates overall: PASS", text)
    out_path = os.path.join(self.create_tempdir().full_path, "nested", "report.json")
    perf_parity.write_report_json(report, out_path)
    with open(out_path, encoding="utf-8") as f:
      payload = json.load(f)
    self.assertTrue(payload["passed"])
    self.assertEqual(payload["legacy"]["model_class"], "Transformer")
    self.assertEqual(payload["m3"]["model_class"], "Qwen3Model")
    self.assertIn("total_estimated_bytes", payload["m3"]["compiled_memory"])
    self.assertNotIn("Real-data step", text)
    self.assertIsNone(payload["m3"]["real_data"])

  def test_format_report_and_write_json_include_real_data_steps(self):
    legacy_steps = perf_parity.RealDataStepMetrics(
        losses=(10.5, 10.25), raw_grad_norms=(3.0, 2.5), batch_checksums=(7, 9)
    )
    m3_steps = perf_parity.RealDataStepMetrics(losses=(10.5, 10.0), raw_grad_norms=(3.0, 2.0), batch_checksums=(7, 8))
    report = perf_parity.evaluate_parity(
        _make_result("legacy", real_data=legacy_steps), _make_result("m3", real_data=m3_steps)
    )
    text = perf_parity.format_report(report)
    self.assertRegex(text, r"\n1\s+10\.5000\s+10\.5000\s+3\s+3\s+yes\n")
    self.assertRegex(text, r"\n2\s+10\.2500\s+10\.0000\s+2\.5\s+2\s+no\n")
    out_path = os.path.join(self.create_tempdir().full_path, "report.json")
    perf_parity.write_report_json(report, out_path)
    with open(out_path, encoding="utf-8") as f:
      payload = json.load(f)
    self.assertEqual(
        payload["legacy"]["real_data"],
        {"losses": [10.5, 10.25], "raw_grad_norms": [3.0, 2.5], "batch_checksums": [7, 9]},
    )
    self.assertEqual(payload["m3"]["real_data"]["batch_checksums"], [7, 8])

  def test_batch_checksum_changes_with_token_order_and_float_values(self):
    def checksum(**arrays):
      return int(perf_parity.batch_checksum({name: jnp.asarray(value) for name, value in arrays.items()}))

    self.assertEqual(checksum(inputs=[[1, 2, 3]]), checksum(inputs=[[1, 2, 3]]))
    # A plain sum is 6 for both orders.
    self.assertNotEqual(checksum(inputs=[[1, 2, 3]]), checksum(inputs=[[3, 2, 1]]))
    # Casting to an integer would turn both pixel values into 0.
    self.assertNotEqual(checksum(images=[[0.25]]), checksum(images=[[0.5]]))

  def test_rejects_invalid_driver_and_parameters(self):
    argv = _tiny_qwen3_argv(self.create_tempdir().full_path)
    with self.assertRaisesRegex(ValueError, "m3_driver must be 'train'"):
      perf_parity.run_parity_benchmark(argv, m3_driver="loop")
    with self.assertRaisesRegex(ValueError, "warmup_steps must be >= 0"):
      perf_parity.run_parity_benchmark(argv, warmup_steps=-1)
    with self.assertRaisesRegex(ValueError, "measure_steps must be >= 1"):
      perf_parity.run_parity_benchmark(argv, measure_steps=0, compile_only=False)
    with self.assertRaisesRegex(ValueError, "peak_tflops must be > 0"):
      perf_parity.run_parity_benchmark(argv, peak_tflops=0.0)
    with self.assertRaisesRegex(ValueError, "loss_parity_steps must be >= 1"):
      perf_parity.run_parity_benchmark(argv, real_data_loss_parity=True, loss_parity_steps=0)
    with self.assertRaisesRegex(ValueError, "cannot be combined with compile_only"):
      perf_parity.run_parity_benchmark(argv, real_data_loss_parity=True, compile_only=True)
    synthetic_argv = _tiny_qwen3_argv(self.create_tempdir().full_path, dataset_type="synthetic")
    with self.assertRaisesRegex(ValueError, "real_data_loss_parity needs a real dataset"):
      perf_parity.run_parity_benchmark(synthetic_argv, real_data_loss_parity=True)
    offload_argv = _tiny_qwen3_argv(
        self.create_tempdir().full_path, optimizer_memory_host_offload="true", **_LOCAL_GRAIN_DATA
    )
    with self.assertRaisesRegex(ValueError, "skips when optimizer_memory_host_offload=true"):
      perf_parity.run_parity_benchmark(offload_argv, real_data_loss_parity=True)


class PerfParityEndToEndTest(absltest.TestCase):
  """Runs tiny Qwen3 side-by-side comparisons end-to-end on CPU."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def test_train_driver_end_to_end_fsdp(self):
    report = perf_parity.run_parity_benchmark(
        _tiny_qwen3_argv(self.output_dir),
        m3_driver="train",
        warmup_steps=1,
        measure_steps=2,
        peak_tflops=100.0,
    )
    self.assertEqual(report.legacy.num_params, report.m3.num_params)
    self.assertGreater(report.m3.num_params, 0)
    self.assertEqual(report.legacy.model_class, "Transformer")
    self.assertEqual(report.m3.model_class, "Qwen3Model")
    self.assertTrue(math.isfinite(report.legacy.last_loss))
    self.assertTrue(math.isfinite(report.m3.last_loss))
    self.assertGreater(report.legacy.tokens_per_sec_per_device, 0.0)
    self.assertGreater(report.m3.tokens_per_sec_per_device, 0.0)
    self.assertGreater(report.m3.mfu, 0.0)
    self.assertIsNotNone(report.legacy.compiled_memory)
    self.assertIsNotNone(report.m3.compiled_memory)
    self.assertGreater(report.m3.compiled_memory.total_estimated_bytes, 0)
    if len(jax.devices()) > 1:
      self.assertGreater(report.legacy.hlo_collectives.all_gather, 0)
      self.assertGreater(report.m3.hlo_collectives.all_gather, 0)

  def test_compile_only_skips_step_execution(self):
    report = perf_parity.run_parity_benchmark(
        _tiny_qwen3_argv(self.output_dir),
        compile_only=True,
    )
    self.assertEqual(report.legacy.driver, "train")
    self.assertEqual(report.m3.driver, "train")
    self.assertEqual(report.legacy.model_class, "Transformer")
    self.assertEqual(report.m3.model_class, "Qwen3Model")
    self.assertEqual(report.legacy.measure_steps, 0)
    self.assertEqual(report.m3.measure_steps, 0)
    self.assertIsNone(report.m3.mean_step_time_s)
    self.assertIsNone(report.m3.last_loss)
    self.assertIsNone(report.throughput_ratio)
    self.assertIsNotNone(report.hbm_ratio)
    self.assertEqual(report.legacy.num_params, report.m3.num_params)
    gate_names = {o.name for o in report.outcomes}
    self.assertEqual(gate_names, {"param_count", "hbm"})

  def test_real_data_loss_parity_records_each_step_on_identical_batches(self):
    report = perf_parity.run_parity_benchmark(
        # Caps the clipped learning/grad_norm at 0.001, so only pre-clipping norms can exceed 0.01.
        _tiny_qwen3_argv(self.output_dir, gradient_clipping_threshold="0.001", **_LOCAL_GRAIN_DATA),
        real_data_loss_parity=True,
        loss_parity_steps=2,
        warmup_steps=0,
        measure_steps=1,
    )
    for result in (report.legacy, report.m3):
      self.assertLen(result.real_data.losses, 2)
      self.assertLen(result.real_data.raw_grad_norms, 2)
      self.assertTrue(all(math.isfinite(v) for v in result.real_data.losses + result.real_data.raw_grad_norms))
      self.assertGreater(min(result.real_data.raw_grad_norms), 0.01)
      self.assertGreater(result.tokens_per_sec_per_device, 0.0)
    self.assertEqual(report.legacy.real_data.batch_checksums, report.m3.real_data.batch_checksums)
    # Synthetic data repeats one batch, so two different checksums show that the runs read the C4 dataset.
    self.assertLen(set(report.m3.real_data.batch_checksums), 2)


if __name__ == "__main__":
  absltest.main()
