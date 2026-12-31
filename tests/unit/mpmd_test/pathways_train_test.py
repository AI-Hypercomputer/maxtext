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

"""Trains the Shardy MPMD pipeline on Pathways: compile, and feed each step's state to the next.

Shardy MPMD's IFRT IR program compiles only through Pathways' IFRT proxy, so this runs only with JAX_PLATFORMS=proxy
against a Pathways backend of 4 or more TPU devices (e.g. local_pathways.sh on a TPU VM), with shardy-mpmd installed.
"""

import unittest

import jax
import pathwaysutils
import pytest

from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import parity
from maxtext.experimental.mpmd.partir import train

try:
  from maxtext.experimental.mpmd.partir import sdy_mpmd_compat  # pylint: disable=unused-import

  _SKIP = ""
except ModuleNotFoundError as error:  # shardy-mpmd is an optional dependency
  if not (error.name or "").startswith("shardy"):
    raise
  _SKIP = f"needs shardy-mpmd: {error}"


@pytest.mark.tpu_only
@unittest.skipIf(bool(_SKIP), _SKIP)
class PathwaysTrainTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    if not pathwaysutils.is_pathways_backend_used():
      self.skipTest("needs a Pathways backend (JAX_PLATFORMS=proxy): Shardy MPMD programs compile only there")
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices")

  def test_steps_run_and_the_loss_falls(self):
    hparams = hp.Hparams(
        model_name="simple",
        num_layers=4,
        num_stages=2,
        fsdp=2,
        num_microbatches=4,
        per_device_batch_size=4,
        max_target_length=128,
        steps=3,
        warmup_steps=1,
    )
    # A step that rejected its predecessor's output ("Input signature does not match") would raise here.
    result = train.run_training(hparams)
    self.assertEqual(result.stats.num_steps, 3)
    self.assertLess(result.stats.loss, result.stats.first_loss)
    self.assertGreater(result.throughput.tokens_per_second, 0)


def batch_split_deepseek(**kw):
  """deepseek3-tiny with MaxText's batch-split schedule: 1 dense and 3 MoE layers over 2 stages of 2 devices."""
  overrides = ("n_routing_groups=4", "topk_routing_group=2") + tuple(kw.pop("maxtext_overrides", ()))
  return hp.Hparams(
      model_name="deepseek3-tiny",
      num_layers=4,
      first_num_dense_layers=1,
      num_stages=2,
      per_device_batch_size=4,
      max_target_length=512,
      batch_split=True,
      maxtext_overrides=overrides,
      **kw,
  )


@pytest.mark.tpu_only
@unittest.skipIf(bool(_SKIP), _SKIP)
class PathwaysBatchSplitTest(unittest.TestCase):
  """--batch_split: each MoE layer runs MaxText's batch-split layer, which only TPUs run (Splash attention)."""

  def setUp(self):
    super().setUp()
    if not pathwaysutils.is_pathways_backend_used():
      self.skipTest("needs a Pathways backend (JAX_PLATFORMS=proxy): Shardy MPMD programs compile only there")
    if len(jax.devices()) < 4:
      self.skipTest("needs 4 devices")

  def test_steps_run_and_the_loss_falls(self):
    for parallelism in ({"expert": 2}, {"fsdp": 2}):
      with self.subTest(**parallelism):
        hparams = batch_split_deepseek(num_microbatches=2, steps=3, warmup_steps=1, **parallelism)
        result = train.run_training(hparams)
        self.assertEqual(result.stats.num_steps, 3)
        self.assertLess(result.stats.loss, result.stats.first_loss)

  def test_parity_with_one_spmd_program(self):
    """MPMD against one SPMD program over stage 0's devices (the layer does not run on one device), float32.

    Every expert is routed (topk_routing_group=4 of 4 groups, 16 of 16 experts), so that no near-tie can send a token
    to another expert in one program than in the other.
    """
    hparams = batch_split_deepseek(
        expert=2,
        num_microbatches=2,
        steps=3,
        maxtext_overrides=(
            "topk_routing_group=4",
            "num_experts_per_tok=16",
            "dtype=float32",
            "matmul_precision=highest",
        ),
    )
    with jax.default_matmul_precision("highest"):
      result = parity.check_parity(hparams, floor_microbatches=1)
    # parity.py's own defaults: loss 1e-4, parameters and step-1 gradients 1e-2 (rel. L2), each widened to 4 x the floor.
    tolerances = (1e-4, 1e-2, 1e-2, 4.0)
    self.assertTrue(result.passed(*tolerances), result.report(*tolerances))


if __name__ == "__main__":
  # Under pytest, tests/__init__.py registers the Pathways proxy backend; run directly, this file must, before the
  # backend is first used. A no-op unless JAX_PLATFORMS names proxy.
  pathwaysutils.initialize()
  unittest.main()
