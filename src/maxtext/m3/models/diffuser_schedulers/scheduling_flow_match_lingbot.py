# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Few-step distilled flow-matching scheduler for LingBot-World causal rollouts."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np


class FlowMatchLingBotScheduler:
  """Exact FlowMatch few-step scheduler matching `WanI2VFast` + `FlowUniPCMultistepScheduler`."""

  def __init__(self, num_train_timesteps: int = 1000, shift: float = 1.0):
    """Initializes unshifted `(sigma_max, sigma_min)` bounds (`shift=1.0` default).

    Matches upstream `FlowUniPCMultistepScheduler.__init__` verbatim: `sigma_max` and `sigma_min`
    are computed with `shift=1.0` at construction time, while `set_timesteps(shift=10.0, ...)`
    applies dynamic time shifting to the active schedule.
    """
    self.num_train_timesteps = int(num_train_timesteps)
    self.shift = float(shift)
    alphas = np.linspace(1.0, 1.0 / self.num_train_timesteps, self.num_train_timesteps)[::-1].copy()
    sigmas_init = (1.0 - alphas).astype(np.float32)
    if self.shift != 1.0:
      sigmas_init = (self.shift * sigmas_init / (1.0 + (self.shift - 1.0) * sigmas_init)).astype(np.float32)
    self.sigma_max = float(sigmas_init[0])
    self.sigma_min = float(sigmas_init[-1])
    self.all_timesteps = np.array([], dtype=np.int64)
    self.all_sigmas = np.array([], dtype=np.float32)
    self.timesteps = np.array([], dtype=np.int64)

  def set_timesteps(
      self,
      num_train_timesteps: int = 1000,
      shift: float | None = None,
      timesteps_index: Sequence[int] = (0, 179, 358, 679),
  ) -> None:
    """Computes shifted flow-matching sigmas and selects active inference timesteps."""
    shift_val = self.shift if shift is None else float(shift)
    num_steps = int(num_train_timesteps)
    sigmas_f64 = np.linspace(self.sigma_max, self.sigma_min, num_steps + 1, dtype=np.float64)[:-1]
    sigmas_f64 = shift_val * sigmas_f64 / (1.0 + (shift_val - 1.0) * sigmas_f64)
    self.all_timesteps = (sigmas_f64 * self.num_train_timesteps).astype(np.int64)
    self.all_sigmas = np.concatenate([sigmas_f64, [0.0]]).astype(np.float32)
    self.timesteps = self.all_timesteps[list(timesteps_index)]

  def sigma_for_timestep(self, timestep: int | float | np.ndarray | jax.Array) -> float:
    """Resolves `sigma_t` via `argmin(|all_timesteps - t|)` (`pos = 0` on duplicate integer timesteps)."""
    t_val = int(np.asarray(timestep).item())
    idx = int(np.argmin(np.abs(self.all_timesteps - t_val)))
    return float(self.all_sigmas[idx])

  def index_for_timestep(self, timestep: int | float | np.ndarray | jax.Array) -> int:
    """Resolves schedule index matching `FlowUniPCMultistepScheduler.index_for_timestep` (`pos = 1` on duplicates)."""
    t_val = int(np.asarray(timestep).item())
    matches = np.flatnonzero(self.all_timesteps == t_val)
    if len(matches) == 0:
      return int(np.argmin(np.abs(self.all_timesteps - t_val)))
    return int(matches[1] if len(matches) > 1 else matches[0])

  def convert_flow_pred_to_x0(
      self,
      flow_pred: jax.Array,
      xt: jax.Array,
      timestep: int | float | np.ndarray | jax.Array,
  ) -> jax.Array:
    """Computes `x0 = xt - sigma_t * flow_pred` matching `WanI2VFast._convert_flow_pred_to_x0`."""
    sigma_t = self.sigma_for_timestep(timestep)
    acc_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    x0 = xt.astype(acc_dtype) - jnp.asarray(sigma_t, dtype=acc_dtype) * flow_pred.astype(acc_dtype)
    return x0.astype(flow_pred.dtype)

  def add_noise(
      self,
      original_samples: jax.Array,
      noise: jax.Array,
      timestep: int | float | np.ndarray | jax.Array,
  ) -> jax.Array:
    """Forward flow-matching interpolation `(1 - sigma) * x0 + sigma * eps` using `index_for_timestep` (`pos = 1`)."""
    idx = self.index_for_timestep(timestep)
    sigma = jnp.float32(self.all_sigmas[idx])
    noisy = (jnp.float32(1.0) - sigma) * original_samples.astype(jnp.float32) + sigma * noise.astype(jnp.float32)
    return noisy.astype(original_samples.dtype)
