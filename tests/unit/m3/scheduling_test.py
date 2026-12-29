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

"""Parity tests of the JAX schedulers against the diffusers (torch) schedulers."""

import unittest

import pytest

pytest.importorskip("diffusers")  # the schedulers need diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from diffusers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.diffuser_schedulers.scheduling_unipc_multistep import FlaxUniPCMultistepScheduler

try:
  import torch
except ImportError:
  torch = None
# pylint: enable=wrong-import-position

# Wan-AI/Wan2.1-T2V-14B-Diffusers scheduler/scheduler_config.json (also stored in converted checkpoints).
WAN21_UNIPC_CONFIG = {
    "_class_name": "UniPCMultistepScheduler",
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "beta_start": 0.0001,
    "disable_corrector": [],
    "dynamic_thresholding_ratio": 0.995,
    "final_sigmas_type": "zero",
    "flow_shift": 3.0,
    "lower_order_final": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "sample_max_value": 1.0,
    "solver_order": 2,
    "solver_p": None,
    "solver_type": "bh2",
    "steps_offset": 0,
    "thresholding": False,
    "timestep_spacing": "linspace",
    "trained_betas": None,
    "use_beta_sigmas": False,
    "use_exponential_sigmas": False,
    "use_flow_sigmas": True,
    "use_karras_sigmas": False,
}

_SHAPE = (1, 4, 3, 8, 8)  # small [B, C, F, H, W] latent


def _fake_model(sample: np.ndarray, t: float) -> np.ndarray:
  """Deterministic stand-in for the transformer: a smooth function of the sample and the timestep."""
  return (0.5 * np.cos(t / 1000.0) * sample + 0.1 * np.sin(sample + t / 500.0)).astype(np.float32)


def _ref_unipc(**overrides):
  config = {k: v for k, v in WAN21_UNIPC_CONFIG.items() if not k.startswith("_")}
  return UniPCMultistepScheduler(**{**config, **overrides})


@unittest.skipIf(torch is None, "needs torch (diffusers reference schedulers)")
class UniPCParityTest(unittest.TestCase):
  """`FlaxUniPCMultistepScheduler` (Wan 2.1 config) vs `diffusers.UniPCMultistepScheduler`.

  Flow sigmas / `flow_prediction`: `set_timesteps` and a full sampling loop for solver orders 1-3. Manual run (needs
  torch; CPU, no network): `JAX_PLATFORMS=cpu python -m pytest tests/unit/m3/scheduling_test.py`.
  """

  def test_from_config_ignores_diffusers_keys(self):
    scheduler, state = FlaxUniPCMultistepScheduler.from_config(WAN21_UNIPC_CONFIG, flow_shift=5.0)
    self.assertEqual(scheduler.config.flow_shift, 5.0)
    self.assertEqual(scheduler.config.prediction_type, "flow_prediction")
    self.assertIsNotNone(state)

  def test_set_timesteps(self):
    for flow_shift in (3.0, 5.0):
      for num_steps in (10, 50):
        with self.subTest(flow_shift=flow_shift, num_steps=num_steps):
          scheduler, state = FlaxUniPCMultistepScheduler.from_config(WAN21_UNIPC_CONFIG, flow_shift=flow_shift)
          state = scheduler.set_timesteps(state, num_inference_steps=num_steps, shape=_SHAPE)
          ref = _ref_unipc(flow_shift=flow_shift)
          ref.set_timesteps(num_steps)
          np.testing.assert_array_equal(np.asarray(state.timesteps), ref.timesteps.numpy())
          np.testing.assert_allclose(np.asarray(state.sigmas), ref.sigmas.numpy(), rtol=0, atol=1e-6)

  def test_sampling_loop(self):
    """Every step of a sampling loop (predictor + corrector, warmup and lower-order final steps)."""
    num_steps = 12
    for solver_order in (1, 2, 3):
      with self.subTest(solver_order=solver_order):
        scheduler, state = FlaxUniPCMultistepScheduler.from_config(
            WAN21_UNIPC_CONFIG, flow_shift=5.0, solver_order=solver_order
        )
        state = scheduler.set_timesteps(state, num_inference_steps=num_steps, shape=_SHAPE)
        ref = _ref_unipc(flow_shift=5.0, solver_order=solver_order)
        ref.set_timesteps(num_steps)

        x0 = np.random.default_rng(0).standard_normal(_SHAPE).astype(np.float32)
        ours, theirs = jnp.asarray(x0), torch.from_numpy(x0.copy())
        for i, t in enumerate(np.asarray(state.timesteps)):
          ours, state = scheduler.step(state, jnp.asarray(_fake_model(np.asarray(ours), float(t))), t, ours).to_tuple()
          theirs = ref.step(torch.from_numpy(_fake_model(theirs.numpy(), float(t))), ref.timesteps[i], theirs).prev_sample
          np.testing.assert_allclose(
              np.asarray(ours), theirs.numpy(), rtol=0, atol=2e-5, err_msg=f"solver_order={solver_order} step {i}"
          )

  def test_sampling_loop_duplicate_int_timesteps(self):
    """High shift/step counts repeat truncated int32 timesteps; history lookup must use `step_index`."""
    num_steps = 101
    for solver_order in (2, 3):
      with self.subTest(solver_order=solver_order):
        scheduler, state = FlaxUniPCMultistepScheduler.from_config(
            WAN21_UNIPC_CONFIG, flow_shift=10.0, solver_order=solver_order
        )
        state = scheduler.set_timesteps(state, num_inference_steps=num_steps, shape=_SHAPE)
        state = scheduler.set_begin_index(state, 0)
        ref = _ref_unipc(flow_shift=10.0, solver_order=solver_order)
        ref.set_timesteps(num_steps)
        ref.set_begin_index(0)
        self.assertEqual(int(state.timesteps[0]), int(state.timesteps[1]))

        x0 = np.random.default_rng(7).standard_normal(_SHAPE).astype(np.float32)
        ours, theirs = jnp.asarray(x0), torch.from_numpy(x0.copy())
        for i in range(6):
          t = np.asarray(state.timesteps)[i]
          # Vary the model output by O(1) each step so `m_i - m_0` is not masked by `1 - sigma_t ~ 1e-3`.
          step_offset = np.float32((-1) ** i)
          ours_out = _fake_model(np.asarray(ours), float(t)) + step_offset
          theirs_out = _fake_model(theirs.numpy(), float(t)) + step_offset
          ours, state = scheduler.step(state, jnp.asarray(ours_out), t, ours).to_tuple()
          theirs = ref.step(torch.from_numpy(theirs_out), ref.timesteps[i], theirs).prev_sample
          self.assertTrue(np.all(np.isfinite(np.asarray(ours))), msg=f"solver_order={solver_order} step {i}")
          np.testing.assert_allclose(
              np.asarray(ours), theirs.numpy(), rtol=0, atol=2e-5, err_msg=f"solver_order={solver_order} step {i}"
          )


class UniPCScheduleTest(unittest.TestCase):
  """Schedule invariants of `FlaxUniPCMultistepScheduler` that do not require torch."""

  def test_duplicate_timesteps_index_distinct_sigmas(self):
    shape = (1, 2, 1, 2, 2)
    x0 = jnp.asarray(np.random.default_rng(4).standard_normal(shape).astype(np.float32))
    scheduler, state = FlaxUniPCMultistepScheduler.from_config(WAN21_UNIPC_CONFIG, flow_shift=10.0, solver_order=3)
    state = scheduler.set_timesteps(state, num_inference_steps=101, shape=shape)
    self.assertEqual(int(state.timesteps[0]), int(state.timesteps[1]))
    x = x0
    for i in range(6):
      t = state.timesteps[i]
      x, state = scheduler.step(state, jnp.ones_like(x) * (0.2 * (i + 1)), t, x).to_tuple()
      self.assertTrue(np.all(np.isfinite(np.asarray(x))), msg=f"step {i}")

    # Perturbing only history sigma[1] (with timestep[0] == timestep[1]) right before step 2 tests predictor lookup,
    # and right before step 3 tests corrector lookup (at step 3 predictor reads sigma[2], corrector reads sigma[1]).
    for perturb_step, disable_corrector in ((2, [0, 1, 2]), (3, [])):
      with self.subTest(perturb_step=perturb_step):
        sched, st_a = FlaxUniPCMultistepScheduler.from_config(
            WAN21_UNIPC_CONFIG, flow_shift=10.0, solver_order=2, disable_corrector=disable_corrector
        )
        st_a = sched.set_timesteps(st_a, num_inference_steps=101, shape=shape)
        xa = x0
        for i in range(perturb_step):
          xa, st_a = sched.step(st_a, jnp.ones_like(x0) * (0.2 * (i + 1)), st_a.timesteps[i], xa).to_tuple()
        st_b = st_a.replace(sigmas=st_a.sigmas.at[1].set(st_a.sigmas[1] - 0.0005))
        out = jnp.ones_like(x0) * (0.2 * (perturb_step + 1))
        ya, _ = sched.step(st_a, out, st_a.timesteps[perturb_step], xa).to_tuple()
        yb, _ = sched.step(st_b, out, st_b.timesteps[perturb_step], xa).to_tuple()
        self.assertFalse(np.allclose(np.asarray(ya), np.asarray(yb), atol=1e-7))

  def test_repeated_set_timesteps_without_flow_sigmas(self):
    scheduler = FlaxUniPCMultistepScheduler(use_flow_sigmas=False)
    reused = scheduler.set_timesteps(scheduler.create_state(), num_inference_steps=20, shape=_SHAPE)
    reused = scheduler.set_timesteps(reused, num_inference_steps=50, shape=_SHAPE)
    fresh = scheduler.set_timesteps(scheduler.create_state(), num_inference_steps=50, shape=_SHAPE)
    np.testing.assert_array_equal(np.asarray(reused.timesteps), np.asarray(fresh.timesteps))
    np.testing.assert_array_equal(np.asarray(reused.sigmas), np.asarray(fresh.sigmas))

  def test_add_noise_flow_and_vp_modes(self):
    shape = (2, 2, 1, 2, 2)
    rng = np.random.default_rng(5)
    sample = jnp.asarray(rng.standard_normal(shape).astype(np.float32))
    noise = jnp.asarray(rng.standard_normal(shape).astype(np.float32))

    flow_sched, flow_state = FlaxUniPCMultistepScheduler.from_config(WAN21_UNIPC_CONFIG, flow_shift=3.0)
    with self.assertRaisesRegex(ValueError, "set_timesteps"):
      flow_sched.add_noise(flow_state, sample, noise, jnp.array([500, 200]))
    flow_state = flow_sched.set_timesteps(flow_state, num_inference_steps=20, shape=shape)

    jit_add_noise = jax.jit(flow_sched.add_noise)
    ts = flow_state.timesteps[jnp.array([2, 10])]
    expected_sigma = flow_state.sigmas[jnp.array([2, 10])].reshape((2, 1, 1, 1, 1))
    expected_flow = np.asarray((1 - expected_sigma) * sample + expected_sigma * noise)
    for fn in (flow_sched.add_noise, jit_add_noise):
      np.testing.assert_allclose(np.asarray(fn(flow_state, sample, noise, ts)), expected_flow, rtol=0, atol=1e-6)
    # begin_index / step_index override timestep lookup, matching diffusers.
    with_begin = flow_sched.set_begin_index(flow_state, 5)
    expected_begin = np.asarray((1 - flow_state.sigmas[5]) * sample + flow_state.sigmas[5] * noise)
    for fn in (flow_sched.add_noise, jit_add_noise):
      np.testing.assert_allclose(np.asarray(fn(with_begin, sample, noise, ts)), expected_begin, rtol=0, atol=1e-6)
    with_step = with_begin.replace(step_index=7)
    t0 = flow_state.timesteps[0]
    expected_step = np.asarray((1 - flow_state.sigmas[7]) * sample + flow_state.sigmas[7] * noise)
    for fn in (flow_sched.add_noise, jit_add_noise):
      np.testing.assert_allclose(np.asarray(fn(with_step, sample, noise, t0)), expected_step, rtol=0, atol=1e-6)

    # Preserves `original_samples.dtype` when `noise` has a wider dtype.
    bf16_sample = sample.astype(jnp.bfloat16)
    bf16_sigma = expected_sigma.astype(jnp.bfloat16)
    bf16_ref = (1 - bf16_sigma) * bf16_sample + bf16_sigma * noise.astype(jnp.bfloat16)
    bf16_expected = np.asarray(bf16_ref, dtype=np.float32)
    for fn in (flow_sched.add_noise, jit_add_noise):
      bf16_out = fn(flow_state, bf16_sample, noise, ts)
      self.assertEqual(bf16_out.dtype, jnp.bfloat16)
      np.testing.assert_allclose(np.asarray(bf16_out, dtype=np.float32), bf16_expected, rtol=1e-2, atol=1e-2)

    vp_sched = FlaxUniPCMultistepScheduler(use_flow_sigmas=False)
    vp_state = vp_sched.create_state()
    vp_ts = jnp.array([10, 500])
    ab = vp_state.common.alphas_cumprod[vp_ts].reshape((2, 1, 1, 1, 1))
    np.testing.assert_allclose(
        np.asarray(vp_sched.add_noise(vp_state, sample, noise, vp_ts)),
        np.asarray(jnp.sqrt(ab) * sample + jnp.sqrt(1 - ab) * noise),
        rtol=0,
        atol=1e-6,
    )


@unittest.skipIf(torch is None, "needs torch (diffusers reference schedulers)")
class FlowMatchParityTest(unittest.TestCase):
  """`FlaxFlowMatchScheduler` vs `diffusers.FlowMatchEulerDiscreteScheduler`.

  The JAX scheduler builds its unshifted sigmas as `linspace(sigma_max, sigma_min, n)` (DiffSynth convention); the
  diffusers reference is given the same unshifted sigmas and applies its own shift.
  """

  @staticmethod
  def _pair(shift, num_steps, extra_one_step=False):
    scheduler = FlaxFlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=extra_one_step)
    state = scheduler.set_timesteps(scheduler.create_state(), num_inference_steps=num_steps)
    n = num_steps + 1 if extra_one_step else num_steps
    unshifted = np.linspace(1.0, 0.0, n, dtype=np.float32)[:num_steps]
    ref = FlowMatchEulerDiscreteScheduler(shift=shift)
    ref.set_timesteps(sigmas=unshifted.tolist())
    return scheduler, state, ref

  def test_set_timesteps(self):
    for shift in (1.0, 3.0, 5.0):
      for extra_one_step in (False, True):
        with self.subTest(shift=shift, extra_one_step=extra_one_step):
          _, state, ref = self._pair(shift, 20, extra_one_step)
          np.testing.assert_allclose(np.asarray(state.sigmas), ref.sigmas.numpy()[:-1], rtol=0, atol=1e-6)
          np.testing.assert_allclose(np.asarray(state.timesteps), ref.timesteps.numpy(), rtol=0, atol=1e-3)

  def test_sampling_loop(self):
    num_steps = 10
    scheduler, state, ref = self._pair(5.0, num_steps, extra_one_step=True)
    x0 = np.random.default_rng(1).standard_normal(_SHAPE).astype(np.float32)
    ours, theirs = jnp.asarray(x0), torch.from_numpy(x0.copy())
    for i, t in enumerate(np.asarray(state.timesteps)):
      ours, state = scheduler.step(state, jnp.asarray(_fake_model(np.asarray(ours), float(t))), t, ours).to_tuple()
      theirs = ref.step(torch.from_numpy(_fake_model(theirs.numpy(), float(t))), ref.timesteps[i], theirs).prev_sample
      np.testing.assert_allclose(np.asarray(ours), theirs.numpy(), rtol=0, atol=1e-5, err_msg=f"step {i}")

  def test_add_noise(self):
    scheduler, state, ref = self._pair(3.0, 20)
    rng = np.random.default_rng(2)
    sample = rng.standard_normal((3,) + _SHAPE[1:]).astype(np.float32)
    noise = rng.standard_normal((3,) + _SHAPE[1:]).astype(np.float32)
    timesteps = np.asarray(state.timesteps)[[0, 7, 19]]
    ours = scheduler.add_noise(state, jnp.asarray(sample), jnp.asarray(noise), jnp.asarray(timesteps))
    theirs = ref.scale_noise(torch.from_numpy(sample), torch.from_numpy(timesteps), torch.from_numpy(noise))
    np.testing.assert_allclose(np.asarray(ours), theirs.numpy(), rtol=0, atol=1e-6)


class FlowMatchTrainingTest(unittest.TestCase):
  """Training helpers of `FlaxFlowMatchScheduler` (no diffusers counterpart: checked against the formulas)."""

  def test_apply_flow_match(self):
    scheduler = FlaxFlowMatchScheduler(shift=3.0, sigma_min=0.0, sigma_max=1.0)
    rng = np.random.default_rng(3)
    latents = rng.standard_normal((2, 4, 3, 8, 8)).astype(np.float32)
    noise = rng.standard_normal((2, 4, 3, 8, 8)).astype(np.float32)
    timesteps = np.array([250.0, 900.0], dtype=np.float32)
    noisy, target, weights = scheduler.apply_flow_match(jnp.asarray(noise), jnp.asarray(latents), jnp.asarray(timesteps))
    t = (timesteps / 1000.0).reshape((-1, 1, 1, 1, 1))
    np.testing.assert_allclose(np.asarray(noisy), (1 - t) * latents + t * noise, rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(target), noise - latents, rtol=0, atol=1e-6)
    self.assertEqual(weights.shape, (2,))

  def test_training_weights_follow_the_schedule(self):
    """Weights are DiffSynth's schedule weights (normalized over the 1000-step training schedule, mean 1).

    Regression for #5418 B3: they used to be normalized over the batch's sampled timesteps, which gave NaN for
    batch 1, weight 0 for the smallest one in every batch, and a ~1000/B loss scale.
    """
    scheduler = FlaxFlowMatchScheduler(shift=3.0)
    schedule = scheduler.set_timesteps(scheduler.create_state(), num_inference_steps=1000, training=True)
    np.testing.assert_allclose(float(jnp.mean(schedule.linear_timesteps_weights)), 1.0, rtol=1e-5)

    def weights(timesteps):
      x = jnp.zeros((len(timesteps), 4, 1, 2, 2))
      return np.asarray(scheduler.apply_flow_match(x, x, jnp.asarray(timesteps, jnp.float32))[2])

    batch = np.array([981.9, 500.0, 120.0, 37.5], np.float32)
    w_batch = weights(batch)
    self.assertTrue(np.all(np.isfinite(w_batch)) and np.all(w_batch > 0))
    for i, t in enumerate(batch):  # each sample's weight does not depend on the rest of the batch
      np.testing.assert_allclose(weights(np.array([t])), w_batch[i : i + 1], rtol=1e-6)
    expected = np.asarray(scheduler.training_weight(schedule, jnp.asarray(batch)))
    np.testing.assert_allclose(w_batch, expected, rtol=1e-6)
    self.assertGreater(w_batch[1], w_batch[0])  # bell around the middle of the schedule

  def test_sample_timesteps_batch_one_is_1d(self):
    timesteps = FlaxFlowMatchScheduler(shift=3.0).sample_timesteps(jax.random.key(0), 1)
    self.assertEqual(timesteps.shape, (1,))

  def test_sample_timesteps_range(self):
    scheduler = FlaxFlowMatchScheduler(shift=3.0)
    timesteps = scheduler.sample_timesteps(jax.random.key(0), 64)
    self.assertEqual(timesteps.shape, (64,))
    self.assertTrue(bool(jnp.all((timesteps >= 0) & (timesteps <= 1000))))


if __name__ == "__main__":
  unittest.main()
