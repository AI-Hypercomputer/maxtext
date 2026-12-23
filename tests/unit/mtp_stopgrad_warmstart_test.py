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

"""Unit tests for stop-gradient MTP training and FP8 blockwise MTP HF dequantization."""

import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.configs import pyconfig
from maxtext.integration.vllm.maxtext_vllm_adapter.mtp import _dequantize_fp8_blockwise


class MtpStopGradAndWarmStartTest(unittest.TestCase):

  def test_config_flag_defaults_false(self):
    cfg = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        run_name="test_mtp_stopgrad_flag",
        mtp_num_layers=1,
        skip_jax_distributed_system=True,
    )
    self.assertFalse(cfg.mtp_stop_gradient_to_backbone)

    cfg_on = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        run_name="test_mtp_stopgrad_flag_on",
        mtp_num_layers=1,
        mtp_stop_gradient_to_backbone=True,
        skip_jax_distributed_system=True,
    )
    self.assertTrue(cfg_on.mtp_stop_gradient_to_backbone)

  def test_dequantize_fp8_blockwise_exact(self):
    rng = np.random.default_rng(0)
    w_fp8 = rng.uniform(-8.0, 8.0, (256, 384)).astype(ml_dtypes.float8_e4m3fn)
    scale_inv = rng.uniform(0.01, 0.05, (2, 3)).astype(np.float32)
    deq = _dequantize_fp8_blockwise(w_fp8, scale_inv)
    self.assertEqual(deq.shape, (256, 384))
    self.assertEqual(deq.dtype, np.float32)
    np.testing.assert_allclose(
        deq[:128, :128],
        w_fp8[:128, :128].astype(np.float32) * scale_inv[0, 0],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        deq[128:, 256:],
        w_fp8[128:, 256:].astype(np.float32) * scale_inv[1, 2],
        rtol=1e-6,
        atol=1e-6,
    )

  def test_stop_gradient_blocks_backbone_and_lm_head_grads(self):
    def loss_fn(params, x, y, stop_grad):
      h = x @ params["backbone"]
      h_in = jax.lax.stop_gradient(h) if stop_grad else h
      mtp_h = h_in @ params["mtp"]
      w_out = jax.lax.stop_gradient(params["lm_head"]) if stop_grad else params["lm_head"]
      logits = mtp_h @ w_out
      log_probs = jax.nn.log_softmax(logits, axis=-1)
      return -jnp.mean(jnp.take_along_axis(log_probs, y[..., None], axis=-1))

    params = {
        "backbone": jnp.ones((8, 8), dtype=jnp.float32) * 0.25,
        "lm_head": jnp.ones((8, 16), dtype=jnp.float32) * 0.1,
        "mtp": jnp.eye(8, dtype=jnp.float32) * 0.5,
    }
    x = jnp.ones((2, 4, 8), dtype=jnp.float32)
    y = jnp.zeros((2, 4), dtype=jnp.int32)

    grads = jax.grad(loss_fn)(params, x, y, True)
    self.assertEqual(float(jnp.max(jnp.abs(grads["backbone"]))), 0.0)
    self.assertEqual(float(jnp.max(jnp.abs(grads["lm_head"]))), 0.0)
    self.assertGreater(float(jnp.max(jnp.abs(grads["mtp"]))), 0.0)


if __name__ == "__main__":
  unittest.main()
