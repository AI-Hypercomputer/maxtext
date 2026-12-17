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

"""End-to-end verification suite for MaxText DP-LoRA SFT.

Covers:
  1. Single-device pure-JAX oracle equivalence vs 4-device (data=2, fsdp=2) and
     (data=2, tensor=2) models with real FSDP/TP-sharded base weights from
     ``from_pretrained``, plus edge cases (zero-norm, all-padding, real/padding
     NaN gradients).
  2. Four DP negative controls: (a) aggregate-before-clip & uncertified updates,
     (b) replica norm overcounting & noise variance / H, (c) reused noise key
     across steps or runs, (d) fixed-size shuffled batch loader vs Poisson.
  3. End-to-end integration of ``MaxTextDPPeftTrainer`` with ``SFTDataHooks``
     and ``SFTTrainingHooks`` across plain DP-SGD (b=1) and BandMF (b=2, b=4)
     with microbatching.
  4. Fail-closed atomic Orbax resume: BandMF async resume bitwise equivalence,
     zero noise reuse across preemption/resume, partial-checkpoint refusal,
     and privacy-mechanism drift refusal (clip norm, batch size, noise scale,
     and BandMF strategy).
"""

import importlib.util
import math
import os
import shutil
import sys
from typing import Any
from unittest import mock

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.trainers.post_train.sft import dp_sft_data
from maxtext.trainers.post_train.sft import dp_trainer
from maxtext.trainers.post_train.sft import hooks as sft_hooks
from maxtext.utils import lora_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
from orbax import checkpoint as ocp
import pytest
from tunix.sft import peft_trainer

pytestmark = [pytest.mark.post_training]

_HAS_DP_DEPS = (
    importlib.util.find_spec("jax_privacy") is not None and importlib.util.find_spec("dp_accounting") is not None
)

_TINY_DP_OVERRIDES = {
    "run_name": "dp_sft_verification_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 1,
    "base_emb_dim": 32,
    "base_mlp_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "head_dim": 16,
    "vocab_size": 64,
    "max_target_length": 8,
    "max_prefill_predict_length": 4,
    "attention": "dot_product",
    "dtype": "float32",
    "weight_dtype": "float32",
    "scan_layers": False,
    "per_device_batch_size": 1.0,
    "skip_jax_distributed_system": True,
    "dataset_type": "synthetic",
    "eval_interval": -1,
    "sharding_tolerance": 0.25,
    "dp_epsilon": 8.0,
    "dp_delta": 1e-5,
    "dp_clip_norm": 1.0,
    "dp_num_bands": 1,
    "dp_expected_participations": 1.0,
    "dp_expected_batch_size": 2,
    "steps": 4,
    "lora": {"enable_lora": True, "lora_rank": 4, "lora_alpha": 8.0, "lora_module_path": ".*mlp/wi_.*"},
}


def _init_config(**overrides) -> pyconfig.HyperParameters:
  """Initializes a tiny DP-SFT config on the current backend."""
  merged = {
      **_TINY_DP_OVERRIDES,
      "hardware": "cpu" if jax.default_backend() == "cpu" else jax.default_backend(),
      "ici_data_parallelism": 2,
      "ici_fsdp_parallelism": 2,
      "ici_tensor_parallelism": 1,
      **overrides,
  }
  return pyconfig.initialize([sys.argv[0], get_test_config_path("post_train/sft_dp.yml")], **merged)


def _base_weight_sharding_axes(model: nnx.Module) -> set[str]:
  """Collects physical mesh axes that actually shard frozen base parameters."""
  axes: set[str] = set()
  nnx.pop(model, nnx.Intermediate)
  for _, var in nnx.to_flat_state(nnx.state(model, nnx.Param)):
    if isinstance(var, nnx.LoRAParam):
      continue
    val = var.get_value()
    shd = getattr(val, "sharding", None)
    spec = getattr(shd, "spec", None)
    if spec is None:
      continue
    for entry in spec:
      if isinstance(entry, str):
        axes.add(entry)
      elif isinstance(entry, tuple):
        axes.update(a for a in entry if isinstance(a, str))
  return axes


def _perturb_lora_b(model: nnx.Module, seed: int = 17, scale: float = 0.25) -> None:
  """Replaces zero-initialized lora_b leaves with deterministic nonzero values."""
  rng = np.random.default_rng(seed)
  nnx.pop(model, nnx.Intermediate)
  for path, var in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam)):
    if "lora_b" not in str(path[-1]):
      continue
    val = var.get_value()
    noise = rng.normal(0.0, scale, size=val.shape).astype(np.float32)
    var.set_value(jax.device_put(jnp.asarray(noise, dtype=val.dtype), val.sharding))


def _copy_all_weights(src_model: nnx.Module, dst_model: nnx.Module, dst_mesh: Mesh) -> None:
  """Copies all Param and LoRAParam arrays from a sharded model to a 1-device model."""
  nnx.pop(src_model, nnx.Intermediate)
  nnx.pop(dst_model, nnx.Intermediate)
  src_flat = dict(nnx.to_flat_state(nnx.state(src_model, (nnx.Param, nnx.LoRAParam))))
  dst_flat = dict(nnx.to_flat_state(nnx.state(dst_model, (nnx.Param, nnx.LoRAParam))))
  if set(src_flat) != set(dst_flat):
    raise AssertionError(f"Weight path mismatch: {set(src_flat) ^ set(dst_flat)}")
  replicated = NamedSharding(dst_mesh, P())
  for path, src_var in src_flat.items():
    src_val = src_var.get_value()
    if jax.dtypes.issubdtype(src_val.dtype, jax.dtypes.prng_key):
      continue
    arr = np.asarray(jax.device_get(src_val))
    dst_flat[path].set_value(jax.device_put(jnp.asarray(arr, dtype=src_val.dtype), replicated))


def _build_sharded_and_oracle_models(
    *,
    parallelism: str = "fsdp",
    perturb_lora: bool = True,
    **extra_overrides,
):
  """Builds a 4-device FSDP/TP-sharded model and a 1-device exact weight copy."""
  if parallelism == "fsdp":
    mesh_overrides = {"ici_data_parallelism": 2, "ici_fsdp_parallelism": 2, "ici_tensor_parallelism": 1}
  elif parallelism == "tensor":
    mesh_overrides = {"ici_data_parallelism": 2, "ici_fsdp_parallelism": 1, "ici_tensor_parallelism": 2}
  else:
    raise ValueError(f"Unsupported parallelism={parallelism!r}")

  cfg_4 = _init_config(**mesh_overrides, **extra_overrides)
  model_4, mesh_4 = model_creation_utils.from_pretrained(cfg_4)
  with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
    model_4 = lora_utils.apply_lora_to_model(model_4, mesh_4, cfg_4)
  if perturb_lora:
    _perturb_lora_b(model_4)

  cfg_1 = _init_config(
      ici_data_parallelism=1,
      ici_fsdp_parallelism=1,
      ici_tensor_parallelism=1,
      **extra_overrides,
  )
  mesh_1 = Mesh(np.array(jax.devices()[:1]).reshape((1,) * len(cfg_1.mesh_axes)), cfg_1.mesh_axes)
  with jax.set_mesh(mesh_1), logical_axis_rules(cfg_1.logical_axis_rules):
    model_1 = model_creation_utils.from_config(cfg_1, mesh=mesh_1, rngs=nnx.Rngs(99))
    model_1 = lora_utils.apply_lora_to_model(model_1, mesh_1, cfg_1)
  _copy_all_weights(model_4, model_1, mesh_1)
  return (cfg_4, mesh_4, model_4), (cfg_1, mesh_1, model_1)


def _build_fast_plan(
    cfg: pyconfig.HyperParameters,
    model: nnx.Module,
    mesh: Mesh,
    *,
    use_zero_sharding: bool = True,
    noise_multiplier: float = 0.5,
    strategy: tuple[float, ...] | None = None,
):
  """Builds a DPExecutionPlan with explicit noise_multiplier (skips slow PLD calibration in unit controls)."""
  param_specs = None
  if use_zero_sharding:
    nnx.pop(model, nnx.Intermediate)
    _, lora_params, _ = nnx.split(model, nnx.LoRAParam, ...)
    param_specs = jax.tree.map(lambda x: x.sharding.spec, nnx.as_pure(lora_params))
  return dp_sft.build_dp_sft_execution_plan(
      cfg,
      batch_axis_name="data",
      param_specs=param_specs,
      mesh=mesh,
      strategy=strategy,
      noise_multiplier=noise_multiplier,
  )


def _make_padded_batch(
    n_real: int, total_size: int, seq_len: int, vocab_size: int, seed: int = 42
) -> dict[str, np.ndarray]:
  """Builds a NumPy padded batch with ``n_real`` active examples and ``total_size - n_real`` padding rows."""
  rng = np.random.default_rng(seed)
  tokens = rng.integers(1, vocab_size, size=(n_real, seq_len), dtype=np.int32)
  targets = rng.integers(1, vocab_size, size=(n_real, seq_len), dtype=np.int32)
  positions = np.broadcast_to(np.arange(seq_len, dtype=np.int32), (n_real, seq_len)).copy()
  seg = np.zeros((n_real, seq_len), dtype=np.int32)
  for i in range(n_real):
    active = max(2, seq_len - (i % max(1, seq_len - 2)))
    seg[i, :active] = 1
  return dp_sft.pad_dp_batch_to_multiple(
      {
          "inputs": tokens,
          "inputs_position": positions,
          "inputs_segmentation": seg,
          "targets": targets,
          "targets_position": positions,
          "targets_segmentation": seg,
      },
      multiple=total_size,
  )


def _place_batch_on_data(batch_np: dict[str, np.ndarray], mesh: Mesh) -> dict[str, jax.Array]:
  shd = NamedSharding(mesh, P("data"))
  return {k: jax.device_put(v, shd) for k, v in batch_np.items()}


def _extract_lora_arrays(model: nnx.Module) -> list[np.ndarray]:
  nnx.pop(model, nnx.Intermediate)
  return [
      np.asarray(jax.device_get(v.get_value()), dtype=np.float32)
      for _, v in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam))
  ]


def _extract_base_arrays(model: nnx.Module) -> list[np.ndarray]:
  nnx.pop(model, nnx.Intermediate)
  return [
      np.asarray(jax.device_get(v.get_value()), dtype=np.float32)
      for _, v in nnx.to_flat_state(nnx.state(model, nnx.Param))
      if not isinstance(v, nnx.LoRAParam)
  ]


def _assert_lora_replicated_identically(test_case: absltest.TestCase, model: nnx.Module) -> None:
  """Asserts every LoRA parameter shard is bitwise identical across devices holding it."""
  nnx.pop(model, nnx.Intermediate)
  for path, var in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam)):
    shards = var.get_value().addressable_shards
    by_index: dict[tuple[Any, ...], list[np.ndarray]] = {}
    for shard in shards:
      by_index.setdefault(shard.index, []).append(np.asarray(shard.data, dtype=np.float32))
    for idx, replicas in by_index.items():
      for replica in replicas[1:]:
        np.testing.assert_array_equal(replicas[0], replica, err_msg=f"Replica drift on {path} slice {idx}")
  test_case.assertNotEmpty(nnx.to_flat_state(nnx.state(model, nnx.LoRAParam)))


def _pure_jax_single_device_oracle(
    model_1: nnx.Module,
    cfg_1: pyconfig.HyperParameters,
    mesh_1: Mesh,
    batch_np: dict[str, np.ndarray],
    *,
    clip_norm: float,
    expected_batch_size: float,
    loss_fn=None,
) -> dict[str, object]:
  """Pure-JAX 1-device reference DP-SGD clipped-gradient computation (no vmap or jax_privacy)."""
  loss_impl = dp_sft.compute_maxtext_per_example_loss if loss_fn is None else loss_fn
  nnx.pop(model_1, nnx.Intermediate)
  graphdef, lora_state, rest_state = nnx.split(model_1, nnx.LoRAParam, ...)
  dp_rules = dp_sft.sanitize_dp_logical_axis_rules(cfg_1.logical_axis_rules)
  is_pad = np.asarray(batch_np["is_padding_example"], dtype=bool)
  n_total = len(is_pad)
  feature_keys = [k for k in batch_np if k != "is_padding_example"]

  def _single_loss(lp, ex):
    m = nnx.merge(graphdef, lp, rest_state, copy=True)
    with logical_axis_rules(dp_rules):
      return loss_impl(m, cfg_1, ex)

  val_and_grad = jax.value_and_grad(_single_loss, argnums=0, has_aux=True)
  replicated = NamedSharding(mesh_1, P())

  norms = np.zeros((n_total,), dtype=np.float32)
  clip_factors = np.zeros((n_total,), dtype=np.float32)
  accum_leaves = [np.zeros(x.shape, dtype=np.float64) for x in jax.tree.leaves(nnx.as_pure(lora_state))]

  with jax.set_mesh(mesh_1):
    for i in range(n_total):
      ex = {k: jax.device_put(jnp.asarray(batch_np[k][i : i + 1]), replicated) for k in feature_keys}
      (_, _), grad_tree = val_and_grad(lora_state, ex)
      grad_leaves = [np.asarray(jax.device_get(x), dtype=np.float64) for x in jax.tree.leaves(nnx.as_pure(grad_tree))]
      sq_sum = sum(float(np.sum(np.square(g))) for g in grad_leaves)
      norm_i = math.sqrt(sq_sum) if math.isfinite(sq_sum) else float("nan")
      norms[i] = float(norm_i)
      if is_pad[i] or not math.isfinite(norm_i):
        clip_factors[i] = 0.0
        continue
      scale_i = min(1.0, clip_norm / max(norm_i, 1e-12)) if norm_i > 0.0 else 1.0
      clip_factors[i] = float(scale_i)
      for idx, g in enumerate(grad_leaves):
        accum_leaves[idx] += g * scale_i

  normalized = [(leaf / float(expected_batch_size)).astype(np.float32) for leaf in accum_leaves]
  return {
      "norms": norms,
      "clip_factors": clip_factors,
      "normalized_clipped_grads": normalized,
  }


class _FixedBatchSampler:
  """Minimal deterministic sampler yielding a preset list of batches for oracle/control tests."""

  def __init__(self, batches: list[dict[str, jax.Array]]):
    self._batches = batches
    self._idx = 0
    self.last_step: int | None = None
    self.secret_key: np.ndarray | None = None

  def set_secret_key(self, key: np.ndarray) -> None:
    self.secret_key = key

  def get_state(self) -> dict[str, Any]:
    return {"step": self._idx, "schedule_check": "fixed"}

  def set_state(self, state: dict[str, Any]) -> None:
    self._idx = int(state["step"])
    self.last_step = self._idx - 1 if self._idx > 0 else None

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, jax.Array]:
    if self._idx >= len(self._batches):
      raise StopIteration
    batch = self._batches[self._idx]
    self.last_step = self._idx
    self._idx += 1
    return batch


# ---------------------------------------------------------------------------
# Reusable DP Audit Detectors
# ---------------------------------------------------------------------------


def _audit_single_record_sensitivity(
    sum_d: np.ndarray, sum_d_prime: np.ndarray, bound: float, rtol: float = 1e-4
) -> float:
  diff = float(np.linalg.norm(sum_d.astype(np.float64) - sum_d_prime.astype(np.float64)))
  if diff > bound * (1.0 + rtol) + 1e-6:
    raise AssertionError(f"Sensitivity bound violated: ||S(D) - S(D')||_2 = {diff:.6f} > {bound:.6f}.")
  return diff


def _audit_noise_variance(noise_vectors: list[np.ndarray], expected_std: float, z_threshold: float = 6.0) -> float:
  stacked = np.concatenate([v.astype(np.float64).ravel() for v in noise_vectors])
  if stacked.size < 1000:
    raise AssertionError(f"Need >= 1000 noise coordinates for variance audit, got {stacked.size}.")
  emp_var = float(np.mean(np.square(stacked)))
  exp_var = float(expected_std) ** 2
  ratio = emp_var / max(exp_var, 1e-30)
  se = math.sqrt(2.0 / float(stacked.size))
  z_score = abs(ratio - 1.0) / se
  if z_score > z_threshold:
    raise AssertionError(
        f"Noise variance mismatch: emp={emp_var:.6e}, exp={exp_var:.6e}, ratio={ratio:.4f}, z={z_score:.2f}."
    )
  return ratio


def _audit_noise_freshness(noise_vectors: list[np.ndarray], max_abs_cos: float | None = None) -> float:
  max_cos = 0.0
  for i, vi_raw in enumerate(noise_vectors):
    vi = vi_raw.astype(np.float64).ravel()
    ni = float(np.linalg.norm(vi))
    if ni <= 0.0:
      raise AssertionError(f"Zero-norm noise vector at draw {i}.")
    # Independent Gaussian draws in R^d satisfy cos ~ N(0, 1/d); 6/sqrt(d) keeps the false-positive rate
    # negligible across all pairs even for tiny unit-test LoRA dims while rejecting noise reuse (|cos| ~= 1).
    threshold = min(0.5, max(0.15, 6.0 / math.sqrt(float(vi.size)))) if max_abs_cos is None else max_abs_cos
    for j in range(i + 1, len(noise_vectors)):
      vj = noise_vectors[j].astype(np.float64).ravel()
      nj = float(np.linalg.norm(vj))
      if nj <= 0.0:
        raise AssertionError(f"Zero-norm noise vector at draw {j}.")
      cos = abs(float(np.dot(vi, vj)) / (ni * nj))
      max_cos = max(max_cos, cos)
      if cos > threshold:
        raise AssertionError(f"Noise reuse detected between draws {i} and {j}: |cos|={cos:.6f} > {threshold:.4f}.")
  return max_cos


def _audit_poisson_batch_sizes(counts: np.ndarray, *, eligible_size: int, sampling_prob: float) -> None:
  counts = np.asarray(counts, dtype=np.float64)
  n_steps = len(counts)
  emp_mean = float(np.mean(counts))
  emp_var = float(np.var(counts, ddof=1))
  if emp_var <= 1e-12:
    raise AssertionError(f"Fixed-size batch loader detected: variance={emp_var:.6e}, mean={emp_mean:.2f}.")
  theo_mean = float(eligible_size) * sampling_prob
  theo_var = float(eligible_size) * sampling_prob * (1.0 - sampling_prob)
  disp_ratio = emp_var / max(theo_var, 1e-12)
  if not 0.35 <= disp_ratio <= 2.5:
    raise AssertionError(
        f"Non-Poisson batch-size variance: emp={emp_var:.4f}, theo={theo_var:.4f}, ratio={disp_ratio:.3f}."
    )
  mean_se = math.sqrt(max(theo_var, 1e-6) / float(n_steps))
  if abs(emp_mean - theo_mean) > max(6.0 * mean_se, 0.25):
    raise AssertionError(f"Batch-size mean mismatch: emp={emp_mean:.4f}, theo={theo_mean:.4f}, se={mean_se:.4f}.")


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for DP-SFT verification")
class DpSftOracleEquivalenceTest(parameterized.TestCase):
  """Single-device oracle equivalence on real FSDP/TP-sharded base weights and clipping edge cases."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  @parameterized.named_parameters(
      ("fsdp_sharded", "fsdp"),
      ("tensor_sharded", "tensor"),
  )
  def test_single_device_oracle_equivalence_sharded_base_weights(self, parallelism: str):
    clip_norm = 0.05
    (cfg_4, mesh_4, model_4), (cfg_1, mesh_1, model_1) = _build_sharded_and_oracle_models(
        parallelism=parallelism,
        perturb_lora=True,
        dp_clip_norm=clip_norm,
        dp_expected_batch_size=4,
        dp_noise_seed=1234,
        steps=2,
    )
    self.assertIn(parallelism, _base_weight_sharding_axes(model_4))

    batch_np = _make_padded_batch(n_real=3, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size)
    oracle = _pure_jax_single_device_oracle(
        model_1, cfg_1, mesh_1, batch_np, clip_norm=clip_norm, expected_batch_size=4.0
    )
    real_factors = oracle["clip_factors"][~batch_np["is_padding_example"]]
    self.assertTrue(np.any(real_factors < 1.0), f"Expected active clipping at C={clip_norm}, got {real_factors}")

    # 1. Compare multi-device clipped_grad_fn norms and normalized clipped sums against 1-device oracle.
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      dp_plan_4, cal_4 = dp_sft.build_dp_sft_execution_plan(
          cfg_4, batch_axis_name="data", param_specs=None, mesh=mesh_4, noise_multiplier=0.5
      )
      nnx.pop(model_4, nnx.Intermediate)
      graphdef, lora_4, rest_4 = nnx.split(model_4, nnx.LoRAParam, ...)
      clipped_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, cfg_4, dp_plan_4)
      placed = _place_batch_on_data(batch_np, mesh_4)
      is_pad = placed.pop("is_padding_example")
      grads_4, aux_4 = jax.jit(lambda lp, b, p: clipped_fn(lp, b, rest_4, is_padding_example=p))(lora_4, placed, is_pad)

    obs_norms = np.asarray(jax.device_get(aux_4.grad_norms), dtype=np.float32)
    np.testing.assert_allclose(obs_norms[:3], oracle["norms"][:3], rtol=1e-4, atol=1e-5)
    self.assertTrue(np.isnan(obs_norms[3]))
    grads_4_leaves = [np.asarray(jax.device_get(x), dtype=np.float32) for x in jax.tree.leaves(nnx.as_pure(grads_4))]
    for leaf_4, leaf_1 in zip(grads_4_leaves, oracle["normalized_clipped_grads"], strict=True):
      np.testing.assert_allclose(leaf_4, leaf_1, rtol=1e-4, atol=1e-5)

    # 2. Fixed-seed noisy update through real MaxTextDPPeftTrainer matches 1-device reference with same seed.
    tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=cfg_4.steps)
    placed_batch = _place_batch_on_data(batch_np, mesh_4)
    sampler = _FixedBatchSampler([placed_batch])
    before_4 = _extract_lora_arrays(model_4)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      trainer = dp_trainer.MaxTextDPPeftTrainer(model_4, optax.sgd(1.0), tunix_cfg, cfg_4, dp_plan_4, cal_4, sampler)
      trainer.train(sampler)
    after_4 = _extract_lora_arrays(model_4)
    self.assertEqual(trainer.dp_steps_executed(), 1)
    _assert_lora_replicated_identically(self, model_4)
    inferred_noisy_4 = [b - a for b, a in zip(before_4, after_4, strict=True)]

    with jax.set_mesh(mesh_1), logical_axis_rules(cfg_1.logical_axis_rules):
      dp_plan_1, _ = dp_sft.build_dp_sft_execution_plan(
          cfg_1, batch_axis_name="data", param_specs=None, mesh=mesh_1, noise_multiplier=0.5
      )
      nnx.pop(model_1, nnx.Intermediate)
      _, lora_1, _ = nnx.split(model_1, nnx.LoRAParam, ...)
      pure_lora_1 = nnx.as_pure(lora_1)
      noise_state = dp_plan_1.noise_addition_transform.init(pure_lora_1)
      treedef = jax.tree.structure(pure_lora_1)
      oracle_grad_tree = jax.tree.unflatten(treedef, [jnp.asarray(x) for x in oracle["normalized_clipped_grads"]])
      noisy_oracle_tree, _ = dp_plan_1.noise_addition_transform.update(oracle_grad_tree, noise_state)
    noisy_oracle_leaves = [np.asarray(jax.device_get(x), dtype=np.float32) for x in jax.tree.leaves(noisy_oracle_tree)]
    for g4, g1 in zip(inferred_noisy_4, noisy_oracle_leaves, strict=True):
      np.testing.assert_allclose(g4, g1, rtol=1e-4, atol=1e-5)

  def test_edge_case_zero_norm_example(self):
    (cfg_4, mesh_4, model_4), (cfg_1, mesh_1, model_1) = _build_sharded_and_oracle_models(
        parallelism="fsdp", perturb_lora=True, dp_clip_norm=1.0, dp_expected_batch_size=4
    )
    batch_np = _make_padded_batch(
        n_real=3, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size, seed=9
    )
    batch_np["targets_segmentation"][0, :] = 0

    oracle = _pure_jax_single_device_oracle(model_1, cfg_1, mesh_1, batch_np, clip_norm=1.0, expected_batch_size=4.0)
    self.assertEqual(oracle["norms"][0], 0.0)
    self.assertTrue(np.all(np.isfinite(oracle["norms"])))

    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      dp_plan, _ = _build_fast_plan(cfg_4, model_4, mesh_4, use_zero_sharding=False)
      nnx.pop(model_4, nnx.Intermediate)
      graphdef, lora_4, rest_4 = nnx.split(model_4, nnx.LoRAParam, ...)
      clipped_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, cfg_4, dp_plan)
      placed = _place_batch_on_data(batch_np, mesh_4)
      is_pad = placed.pop("is_padding_example")
      grads_4, aux_4 = jax.jit(lambda lp, b, p: clipped_fn(lp, b, rest_4, is_padding_example=p))(lora_4, placed, is_pad)

    self.assertEqual(float(np.asarray(jax.device_get(aux_4.grad_norms))[0]), 0.0)
    for leaf_4, leaf_1 in zip(
        [np.asarray(jax.device_get(x), dtype=np.float32) for x in jax.tree.leaves(nnx.as_pure(grads_4))],
        oracle["normalized_clipped_grads"],
        strict=True,
    ):
      self.assertTrue(np.all(np.isfinite(leaf_4)))
      np.testing.assert_allclose(leaf_4, leaf_1, rtol=1e-4, atol=1e-5)

  def test_edge_case_all_padding_batch(self):
    cfg_4 = _init_config(dp_clip_norm=1.0, dp_expected_batch_size=4, steps=1)
    model_4, mesh_4 = model_creation_utils.from_pretrained(cfg_4)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      model_4 = lora_utils.apply_lora_to_model(model_4, mesh_4, cfg_4)
      _perturb_lora_b(model_4)
      dp_plan, cal = _build_fast_plan(cfg_4, model_4, mesh_4)

    all_pad = _make_padded_batch(n_real=0, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size)
    self.assertTrue(bool(np.all(all_pad["is_padding_example"])))

    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      nnx.pop(model_4, nnx.Intermediate)
      graphdef, lora_4, rest_4 = nnx.split(model_4, nnx.LoRAParam, ...)
      clipped_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, cfg_4, dp_plan)
      placed = _place_batch_on_data(all_pad, mesh_4)
      is_pad = placed.pop("is_padding_example")
      grads_4, _ = jax.jit(lambda lp, b, p: clipped_fn(lp, b, rest_4, is_padding_example=p))(lora_4, placed, is_pad)
    for leaf in jax.tree.leaves(nnx.as_pure(grads_4)):
      np.testing.assert_array_equal(np.asarray(jax.device_get(leaf)), np.zeros(leaf.shape, dtype=leaf.dtype))

    # Through real trainer: finite pure-noise update with identical shards across devices.
    before = _extract_lora_arrays(model_4)
    sampler = _FixedBatchSampler([_place_batch_on_data(all_pad, mesh_4)])
    tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=cfg_4.steps)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      trainer = dp_trainer.MaxTextDPPeftTrainer(model_4, optax.sgd(1.0), tunix_cfg, cfg_4, dp_plan, cal, sampler)
      trainer.train(sampler)
    after = _extract_lora_arrays(model_4)
    delta = np.concatenate([(b - a).ravel() for b, a in zip(before, after, strict=True)])
    self.assertTrue(np.all(np.isfinite(delta)))
    self.assertGreater(float(np.linalg.norm(delta)), 0.0)
    _assert_lora_replicated_identically(self, model_4)

  @parameterized.named_parameters(
      ("real_row_nan", False),
      ("padding_row_nan", True),
  )
  def test_edge_case_nan_example_does_not_poison_batch(self, nan_in_padding: bool):
    (cfg_4, mesh_4, model_4), (cfg_1, mesh_1, model_1) = _build_sharded_and_oracle_models(
        parallelism="fsdp", perturb_lora=True, dp_clip_norm=1.0, dp_expected_batch_size=4
    )
    batch_np = _make_padded_batch(
        n_real=3, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size, seed=77
    )
    sentinel_tok = cfg_4.vocab_size - 1
    batch_np["inputs"] = np.where(batch_np["inputs"] == sentinel_tok, 1, batch_np["inputs"])
    bad_idx = 3 if nan_in_padding else 1
    batch_np["inputs"][bad_idx, 0] = sentinel_tok
    if nan_in_padding:
      # Give the padding row active tokens so backward genuinely emits NaN while is_padding_example stays True.
      batch_np["inputs_segmentation"][bad_idx, :4] = 1
      batch_np["targets_segmentation"][bad_idx, :4] = 1

    orig_loss_fn = dp_sft.compute_maxtext_per_example_loss

    def _nan_injecting_loss(model, mt_config, single_example):
      loss_i, n_i = orig_loss_fn(model, mt_config, single_example)
      inp = single_example["inputs"]
      first_tok = inp[0] if inp.ndim == 1 else inp[0, 0]
      bad_loss = jnp.where(first_tok == sentinel_tok, loss_i * jnp.float32(jnp.nan), loss_i)
      return bad_loss, n_i

    oracle = _pure_jax_single_device_oracle(
        model_1, cfg_1, mesh_1, batch_np, clip_norm=1.0, expected_batch_size=4.0, loss_fn=_nan_injecting_loss
    )
    self.assertTrue(np.isnan(oracle["norms"][bad_idx]), "Bad row did not emit NaN gradient in test setup.")

    with mock.patch.object(dp_sft, "compute_maxtext_per_example_loss", side_effect=_nan_injecting_loss):
      with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
        dp_plan, _ = _build_fast_plan(cfg_4, model_4, mesh_4, use_zero_sharding=False)
        nnx.pop(model_4, nnx.Intermediate)
        graphdef, lora_4, rest_4 = nnx.split(model_4, nnx.LoRAParam, ...)
        clipped_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, cfg_4, dp_plan)
        placed = _place_batch_on_data(batch_np, mesh_4)
        is_pad = placed.pop("is_padding_example")
        grads_4, _ = jax.jit(lambda lp, b, p: clipped_fn(lp, b, rest_4, is_padding_example=p))(lora_4, placed, is_pad)

    for leaf_4, leaf_1 in zip(
        [np.asarray(jax.device_get(x), dtype=np.float32) for x in jax.tree.leaves(nnx.as_pure(grads_4))],
        oracle["normalized_clipped_grads"],
        strict=True,
    ):
      self.assertTrue(np.all(np.isfinite(leaf_4)))
      np.testing.assert_allclose(leaf_4, leaf_1, rtol=1e-4, atol=1e-5)


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for DP-SFT verification")
class DpSftNegativeControlsTest(parameterized.TestCase):
  """Verifies that all four DP failure modes are detected."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def test_negative_control_a_aggregate_before_clip_and_uncertified_update(self):
    clip_c = 0.05
    expected_bs = 4
    cfg_4 = _init_config(dp_clip_norm=clip_c, dp_expected_batch_size=expected_bs, steps=2)
    model_4, mesh_4 = model_creation_utils.from_pretrained(cfg_4)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      model_4 = lora_utils.apply_lora_to_model(model_4, mesh_4, cfg_4)
      _perturb_lora_b(model_4)
      dp_plan, cal = _build_fast_plan(cfg_4, model_4, mesh_4)
      other_plan, _ = _build_fast_plan(cfg_4, model_4, mesh_4)

    batch_d = _make_padded_batch(
        n_real=3, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size, seed=101
    )
    batch_d_prime = {k: v.copy() for k, v in batch_d.items()}
    batch_d_prime["is_padding_example"][1] = True

    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      nnx.pop(model_4, nnx.Intermediate)
      graphdef, lora_4, rest_4 = nnx.split(model_4, nnx.LoRAParam, ...)
      clipped_fn = dp_sft.make_dp_clipped_grad_fn(graphdef, cfg_4, dp_plan)

      def _eval_sum(b_np):
        placed = _place_batch_on_data(b_np, mesh_4)
        is_pad = placed.pop("is_padding_example")
        grads, _ = jax.jit(lambda lp, b, p: clipped_fn(lp, b, rest_4, is_padding_example=p))(lora_4, placed, is_pad)
        return np.concatenate(
            [np.asarray(jax.device_get(x), dtype=np.float32).ravel() for x in jax.tree.leaves(nnx.as_pure(grads))]
        )

      sum_d = _eval_sum(batch_d)
      sum_d_prime = _eval_sum(batch_d_prime)
    _audit_single_record_sensitivity(sum_d, sum_d_prime, bound=clip_c / expected_bs)

    # Broken aggregate-before-clip control: opposite-sign gradients cancel in D, revealing 2x sensitivity on D'.
    vecs_d = np.array([[10.0, 0.0], [-10.0, 0.0]], dtype=np.float64)
    vecs_dp = np.array([[10.0, 0.0]], dtype=np.float64)

    def _broken_agg_before_clip(vs):
      agg = np.sum(vs, axis=0)
      n = float(np.linalg.norm(agg))
      return (agg * min(1.0, clip_c / max(n, 1e-12))) / expected_bs

    # Two neighboring batches where adding one opposite-direction record flips the aggregate vector.
    vecs_flip_d = np.array([[10.0, 0.0], [-20.0, 0.0]], dtype=np.float64)
    with self.assertRaisesRegex(AssertionError, "Sensitivity bound violated"):
      _audit_single_record_sensitivity(
          _broken_agg_before_clip(vecs_flip_d), _broken_agg_before_clip(vecs_dp), bound=clip_c / expected_bs
      )
    del vecs_d

    # Monitor refuses both uncertified updates and updates certified for a different DPExecutionPlan.
    tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=cfg_4.steps)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      trainer = dp_trainer.MaxTextDPPeftTrainer(
          model_4, optax.sgd(1.0), tunix_cfg, cfg_4, dp_plan, cal, _FixedBatchSampler([])
      )
      raw_grads = jax.tree.map(jnp.ones_like, nnx.state(trainer.model, nnx.LoRAParam))
      with self.assertRaisesRegex(ValueError, "only accepts gradients"):
        trainer.optimizer.update(trainer.model, raw_grads)
      with self.assertRaisesRegex(ValueError, "only accepts gradients"):
        trainer.optimizer.update(trainer.model, raw_grads, dp_clipped_grads=dp_trainer.ClippedGradCertificate(other_plan))

  def test_negative_control_b_and_c_noise_variance_and_freshness(self):
    num_steps = 12
    cfg_4 = _init_config(
        dp_clip_norm=1.0,
        dp_expected_batch_size=4,
        dp_num_bands=1,
        dp_noise_seed=None,
        steps=num_steps,
    )
    model_4, mesh_4 = model_creation_utils.from_pretrained(cfg_4)
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      model_4 = lora_utils.apply_lora_to_model(model_4, mesh_4, cfg_4)
      dp_plan, cal = _build_fast_plan(cfg_4, model_4, mesh_4, noise_multiplier=1.0)

    all_pad = _make_padded_batch(n_real=0, total_size=4, seq_len=cfg_4.max_target_length, vocab_size=cfg_4.vocab_size)
    placed = _place_batch_on_data(all_pad, mesh_4)
    tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=num_steps)

    # Extract per-step pure noise draws xi_t = (theta_t - theta_{t+1}) * E using SGD(lr=1.0).
    draws: list[np.ndarray] = []
    with jax.set_mesh(mesh_4), logical_axis_rules(cfg_4.logical_axis_rules):
      sampler = _FixedBatchSampler([placed] * num_steps)
      trainer = dp_trainer.MaxTextDPPeftTrainer(model_4, optax.sgd(1.0), tunix_cfg, cfg_4, dp_plan, cal, sampler)
      train_step, _ = trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=True)
      for _ in range(num_steps):
        before = _extract_lora_arrays(trainer.model)
        batch = next(sampler)
        trainer._prepare_inputs(batch)  # pylint: disable=protected-access
        train_step(batch, is_update_step=jnp.array(True, dtype=jnp.bool_))
        trainer._train_steps += 1  # pylint: disable=protected-access
        _assert_lora_replicated_identically(self, trainer.model)
        after = _extract_lora_arrays(trainer.model)
        grad_flat = np.concatenate([(b - a).ravel() for b, a in zip(before, after, strict=True)])
        draws.append(grad_flat * float(cal.expected_batch_size))

    expected_std = float(cal.noise_multiplier * cal.l2_clip_norm)
    # Control (b): true variance matches (sigma * C)^2; under-noising by 1/H (H=2 data replicas) is caught.
    _audit_noise_variance(draws, expected_std=expected_std)
    with self.assertRaisesRegex(AssertionError, "Noise variance mismatch"):
      _audit_noise_variance([d / math.sqrt(2.0) for d in draws], expected_std=expected_std)

    # Control (c): all 12 steps use fresh keys; reusing draw 0 is caught.
    _audit_noise_freshness(draws)
    with self.assertRaisesRegex(AssertionError, "Noise reuse detected"):
      _audit_noise_freshness([draws[0], draws[0]])

    # Control (c2): independent runs with dp_noise_seed=None produce fresh noise, whereas fixed seed reuses it.
    model_4b, mesh_4b = model_creation_utils.from_pretrained(cfg_4)
    with jax.set_mesh(mesh_4b), logical_axis_rules(cfg_4.logical_axis_rules):
      model_4b = lora_utils.apply_lora_to_model(model_4b, mesh_4b, cfg_4)
      dp_plan_b, cal_b = _build_fast_plan(cfg_4, model_4b, mesh_4b, noise_multiplier=1.0)
      sampler_b = _FixedBatchSampler([_place_batch_on_data(all_pad, mesh_4b)])
      before_b = _extract_lora_arrays(model_4b)
      trainer_b = dp_trainer.MaxTextDPPeftTrainer(model_4b, optax.sgd(1.0), tunix_cfg, cfg_4, dp_plan_b, cal_b, sampler_b)
      trainer_b.train(sampler_b)
      after_b = _extract_lora_arrays(model_4b)
    draw_b0 = np.concatenate([(b - a).ravel() for b, a in zip(before_b, after_b, strict=True)]) * float(
        cal_b.expected_batch_size
    )
    _audit_noise_freshness([draws[0], draw_b0])

  @parameterized.named_parameters(
      ("plain_poisson_b1", 1),
      ("cyclic_poisson_b4", 4),
  )
  def test_negative_control_d_poisson_dispersion_vs_fixed_size_loader(self, num_bands: int):
    steps = 200
    cfg = _init_config(steps=steps, dp_num_bands=num_bands, dp_expected_participations=4.0, dp_expected_batch_size=8)
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "fsdp"))
    dp_plan, cal = dp_sft.build_dp_sft_execution_plan(cfg, mesh=mesh, noise_multiplier=1.0)
    iterator = dp_sft_data.make_dp_sft_train_iterator(cfg, mesh, dp_plan.batch_selection_strategy, cal)
    iterator.set_secret_key(dp_trainer.generate_secret_key())

    counts = np.array([int((~np.asarray(next(iterator)["is_padding_example"])).sum()) for _ in range(steps)])
    num_examples = round(cal.expected_batch_size * cal.iterations / cal.expected_participations)
    eligible = num_examples // num_bands
    _audit_poisson_batch_sizes(counts, eligible_size=eligible, sampling_prob=cal.sampling_prob)

    fixed_counts = np.full((steps,), cal.expected_batch_size, dtype=np.int32)
    with self.assertRaisesRegex(AssertionError, "Fixed-size batch loader detected"):
      _audit_poisson_batch_sizes(fixed_counts, eligible_size=eligible, sampling_prob=cal.sampling_prob)


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for DP-SFT verification")
class DpSftIntegrationTest(parameterized.TestCase):
  """End-to-end tests of MaxTextDPPeftTrainer wired to real SFTDataHooks and SFTTrainingHooks."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  @parameterized.named_parameters(
      ("dpsgd_b1", 1, None),
      ("bandmf_b2_microbatch2", 2, 2),
      ("bandmf_b4", 4, None),
  )
  def test_real_hooks_and_dp_trainer_e2e(self, num_bands: int, microbatch_size: int | None):
    import dp_accounting  # pylint: disable=import-outside-toplevel

    out_dir = self.create_tempdir().full_path
    tb_dir = self.create_tempdir().full_path
    steps = 4
    cfg = _init_config(
        base_output_directory=out_dir,
        tensorboard_dir=tb_dir,
        steps=steps,
        dp_num_bands=num_bands,
        dp_microbatch_size=microbatch_size,
        dp_expected_participations=1.0,
        dp_expected_batch_size=4,
        dp_epsilon=8.0,
    )
    model, mesh = model_creation_utils.from_pretrained(cfg)
    self.assertIn("fsdp", _base_weight_sharding_axes(model))

    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      model = lora_utils.apply_lora_to_model(model, mesh, cfg)
      dp_plan, calibration = dp_trainer.build_dp_plan(cfg, model, mesh)

      # Independent PLD re-verification against target epsilon.
      accountant = dp_accounting.pld.PLDAccountant(dp_plan.neighboring_relation)
      accountant.compose(dp_plan.dp_event)
      recomputed_eps = float(accountant.get_epsilon(cfg.dp_delta))
      self.assertLessEqual(recomputed_eps, cfg.dp_epsilon)
      self.assertAlmostEqual(recomputed_eps, calibration.verified_epsilon, places=5)

      lr_schedule = maxtext_utils.create_learning_rate_schedule(cfg)
      training_hooks = sft_hooks.SFTTrainingHooks(cfg, mesh, lr_schedule, goodput_recorder=None)
      data_hooks = sft_hooks.SFTDataHooks(cfg, mesh, goodput_recorder=None, dp_plan=dp_plan, dp_calibration=calibration)
      tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1000, max_steps=cfg.steps)
      trainer = dp_trainer.MaxTextDPPeftTrainer(
          model, optax.adamw(1e-2), tunix_cfg, cfg, dp_plan, calibration, data_hooks.dp_sampler
      )
      trainer.with_training_hooks(training_hooks)
      trainer.with_data_hooks(data_hooks)

      base_before = _extract_base_arrays(trainer.model)
      lora_before = _extract_lora_arrays(trainer.model)
      trainer.train(data_hooks.train_data_iterator, data_hooks.eval_data_iterator, cache_nnx_graph=True)

    self.assertEqual(trainer.train_steps, steps)
    self.assertEqual(trainer.dp_steps_executed(), steps)
    _assert_lora_replicated_identically(self, trainer.model)

    # Frozen base weights are bit-for-bit unchanged; LoRA weights moved.
    for before, after in zip(base_before, _extract_base_arrays(trainer.model), strict=True):
      np.testing.assert_array_equal(before, after)
    lora_delta = max(
        float(np.max(np.abs(a - b))) for a, b in zip(_extract_lora_arrays(trainer.model), lora_before, strict=True)
    )
    self.assertGreater(lora_delta, 0.0)

    # No raw per-example loss or batch token count leaked into Tunix / training hooks.
    self.assertEqual(float(trainer.metrics_logger.get_metric(trainer.metrics_prefix, "loss", "train")), 0.0)
    priv_norm = float(trainer.metrics_logger.get_metric(trainer.metrics_prefix, "grad_norm", "train"))
    self.assertTrue(math.isfinite(priv_norm) and priv_norm > 0.0)
    self.assertEqual(int(training_hooks.get_total_weights({"targets_segmentation": np.ones((4, 8), dtype=np.int32)})), 0)


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for DP-SFT verification")
class DpSftResumeVerificationTest(parameterized.TestCase):
  """Verifies fail-closed atomic Orbax resume, zero noise reuse across resume, and drift/partial refusals."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def _run_bandmf_job(
      self,
      cfg: pyconfig.HyperParameters,
      checkpoint_dir: str,
      *,
      strategy: tuple[float, ...] = (1.0, 0.5),
      noise_multiplier: float = 0.5,
      enable_async: bool = True,
      preempt_at_step: int | None = None,
  ) -> dp_trainer.MaxTextDPPeftTrainer:
    """Runs a BandMF job with real SFTDataHooks, SFTTrainingHooks, and Orbax checkpoints."""
    model, mesh = model_creation_utils.from_pretrained(cfg)
    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      model = lora_utils.apply_lora_to_model(model, mesh, cfg)
      dp_plan, cal = _build_fast_plan(cfg, model, mesh, noise_multiplier=noise_multiplier, strategy=strategy)
      lr_schedule = maxtext_utils.create_learning_rate_schedule(cfg)
      training_hooks = sft_hooks.SFTTrainingHooks(cfg, mesh, lr_schedule, goodput_recorder=None)
      data_hooks = sft_hooks.SFTDataHooks(cfg, mesh, goodput_recorder=None, dp_plan=dp_plan, dp_calibration=cal)
      options = ocp.CheckpointManagerOptions(save_interval_steps=2, enable_async_checkpointing=enable_async)
      tunix_cfg = peft_trainer.TrainingConfig(
          eval_every_n_steps=1000,
          max_steps=cfg.steps,
          checkpoint_root_directory=checkpoint_dir,
          checkpointing_options=options,
      )
      trainer = dp_trainer.MaxTextDPPeftTrainer(
          model, optax.adamw(1e-2), tunix_cfg, cfg, dp_plan, cal, data_hooks.dp_sampler
      )
      trainer.with_training_hooks(training_hooks)
      trainer.with_data_hooks(data_hooks)
      load_next = data_hooks.load_next_train_batch

      def _load_or_preempt(train_ctx):
        if train_ctx.train_steps == preempt_at_step:
          trainer.checkpoint_manager.wait()
          raise RuntimeError("simulated preemption")
        return load_next(train_ctx)

      with mock.patch.object(data_hooks, "load_next_train_batch", side_effect=_load_or_preempt):
        trainer.train(data_hooks.train_data_iterator, data_hooks.eval_data_iterator, cache_nnx_graph=True)
    return trainer

  def test_bandmf_async_resume_matches_uninterrupted_and_reuses_no_noise(self):
    out_dir = self.create_tempdir().full_path
    tb_dir = self.create_tempdir().full_path
    cfg = _init_config(
        base_output_directory=out_dir,
        tensorboard_dir=tb_dir,
        steps=4,
        dp_num_bands=2,
        dp_expected_batch_size=4,
        dp_noise_seed=19,
    )
    key = dp_trainer.generate_secret_key()
    ckpt_uninterrupted = self.create_tempdir().full_path
    ckpt_resumed = self.create_tempdir().full_path
    with mock.patch.object(dp_trainer, "generate_secret_key", return_value=key):
      uninterrupted = self._run_bandmf_job(cfg, ckpt_uninterrupted, enable_async=True)
      with self.assertRaisesRegex(RuntimeError, "simulated preemption"):
        self._run_bandmf_job(cfg, ckpt_resumed, enable_async=True, preempt_at_step=3)

    # Resume in fresh trainer: must reuse the saved secret key, never generate a new one.
    with mock.patch.object(dp_trainer, "generate_secret_key", side_effect=AssertionError("generated fresh key")):
      resumed = self._run_bandmf_job(cfg, ckpt_resumed, enable_async=True)

    self.assertEqual(resumed.train_steps, 4)
    self.assertEqual(resumed.dp_steps_executed(), 4)
    _assert_lora_replicated_identically(self, resumed.model)
    for expected, actual in zip(
        _extract_lora_arrays(uninterrupted.model), _extract_lora_arrays(resumed.model), strict=True
    ):
      np.testing.assert_array_equal(expected, actual)

    # Restarting at an already-completed checkpoint (step == steps) exits cleanly without extra updates.
    with mock.patch.object(dp_trainer, "generate_secret_key", side_effect=AssertionError("generated fresh key")):
      already_done = self._run_bandmf_job(cfg, ckpt_resumed, enable_async=False)
    self.assertEqual(already_done.train_steps, 4)
    self.assertEqual(already_done.dp_steps_executed(), 4)

    # Direct noise freshness audit across a resume boundary (steps 0,1 pre-resume vs steps 2,3 post-resume).
    cfg_noise = _init_config(steps=4, dp_num_bands=1, dp_expected_batch_size=4, dp_noise_seed=None)
    all_pad = _make_padded_batch(
        n_real=0, total_size=4, seq_len=cfg_noise.max_target_length, vocab_size=cfg_noise.vocab_size
    )
    ckpt_noise = self.create_tempdir().full_path
    options = ocp.CheckpointManagerOptions(save_interval_steps=2, enable_async_checkpointing=False)
    draws: list[np.ndarray] = []

    def _run_two_pure_noise_steps(start_step: int):
      m, mesh = model_creation_utils.from_pretrained(cfg_noise)
      with jax.set_mesh(mesh), logical_axis_rules(cfg_noise.logical_axis_rules):
        m = lora_utils.apply_lora_to_model(m, mesh, cfg_noise)
        plan, cal = _build_fast_plan(cfg_noise, m, mesh, noise_multiplier=1.0)
        placed = _place_batch_on_data(all_pad, mesh)
        sampler = _FixedBatchSampler([placed] * 4)
        t_cfg = peft_trainer.TrainingConfig(
            eval_every_n_steps=1000,
            max_steps=4,
            checkpoint_root_directory=ckpt_noise,
            checkpointing_options=options,
        )
        tr = dp_trainer.MaxTextDPPeftTrainer(m, optax.sgd(1.0), t_cfg, cfg_noise, plan, cal, sampler)
        self.assertEqual(tr.train_steps, start_step)
        train_step, _ = tr.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=True)
        for _ in range(2):
          before = _extract_lora_arrays(tr.model)
          batch = next(sampler)
          tr._prepare_inputs(batch)  # pylint: disable=protected-access
          train_step(batch, is_update_step=jnp.array(True, dtype=jnp.bool_))
          tr._train_steps += 1  # pylint: disable=protected-access
          after = _extract_lora_arrays(tr.model)
          draws.append(
              np.concatenate([(b - a).ravel() for b, a in zip(before, after, strict=True)])
              * float(cal.expected_batch_size)
          )
        tr.checkpoint_manager.save(tr.train_steps, tr.model, tr.optimizer, force=True)
        tr.checkpoint_manager.close()

    _run_two_pure_noise_steps(start_step=0)
    _run_two_pure_noise_steps(start_step=2)
    self.assertLen(draws, 4)
    _audit_noise_freshness(draws)

  def test_resume_refuses_partial_checkpoints_drift_and_maybe_restore(self):
    out_dir = self.create_tempdir().full_path
    tb_dir = self.create_tempdir().full_path
    base_cfg = _init_config(
        base_output_directory=out_dir,
        tensorboard_dir=tb_dir,
        steps=4,
        dp_num_bands=2,
        dp_clip_norm=1.0,
        dp_expected_batch_size=4,
    )
    ckpt_dir = self.create_tempdir().full_path
    trainer = self._run_bandmf_job(base_cfg, ckpt_dir, strategy=(1.0, 0.5), noise_multiplier=0.5, enable_async=False)

    # Base Tunix partial maybe_restore must always fail closed.
    with self.assertRaises(NotImplementedError):
      trainer.checkpoint_manager.maybe_restore(trainer.model, trainer.optimizer)

    # Privacy-mechanism drift on clip norm, expected batch size, noise scale, and BandMF strategy must fail closed.
    base_drift_kwargs = {
        "base_output_directory": out_dir,
        "tensorboard_dir": tb_dir,
        "steps": 4,
        "dp_num_bands": 2,
        "dp_clip_norm": 1.0,
        "dp_expected_batch_size": 4,
    }
    for label, cfg_overrides, plan_kwargs in (
        ("clip_norm_drift", {"dp_clip_norm": 2.0}, {"strategy": (1.0, 0.5), "noise_multiplier": 0.5}),
        ("expected_batch_size_drift", {"dp_expected_batch_size": 8}, {"strategy": (1.0, 0.5), "noise_multiplier": 0.5}),
        ("noise_multiplier_drift", {}, {"strategy": (1.0, 0.5), "noise_multiplier": 1.0}),
        ("bandmf_strategy_drift", {}, {"strategy": (1.0, 0.25), "noise_multiplier": 0.5}),
    ):
      with self.subTest(label):
        drifted_cfg = _init_config(**{**base_drift_kwargs, **cfg_overrides})
        with self.assertRaisesRegex(ValueError, "saved for another privacy mechanism"):
          self._run_bandmf_job(drifted_cfg, ckpt_dir, enable_async=False, **plan_kwargs)

    # Partial checkpoints missing either sampler key or optimizer state must fail closed.
    for missing_item in ("dp_sampler_key", "optimizer_state"):
      with self.subTest(missing_item=missing_item):
        partial_dir = self.create_tempdir().full_path
        shutil.copytree(os.path.join(ckpt_dir, "4"), os.path.join(partial_dir, "4"))
        shutil.rmtree(os.path.join(partial_dir, "4", missing_item))
        with self.assertRaisesRegex(ValueError, rf"lacks \['{missing_item}'\]"):
          self._run_bandmf_job(base_cfg, partial_dir, strategy=(1.0, 0.5), noise_multiplier=0.5, enable_async=False)


if __name__ == "__main__":
  absltest.main()
