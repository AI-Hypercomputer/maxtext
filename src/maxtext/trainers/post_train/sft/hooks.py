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


"""Training and data loading hooks for SFT"""

from typing import override

import jax
import jax.numpy as jnp

from maxtext.common import goodput
from maxtext.trainers.post_train.hooks import BaseTrainingHooks, BaseDataHooks
from maxtext.trainers.post_train.sft import dp_sft_data
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from tunix.sft import peft_trainer


class SFTTrainingHooks(BaseTrainingHooks):
  """Training hooks for SFT."""

  @override
  def get_total_weights(self, batch) -> jax.Array:
    """Calculate the number of non-padded tokens in the batch."""
    if self.config.use_dp_sft:
      # This count is logged every step, and for a Poisson-sampled batch it is a function of the private training
      # data that no DP mechanism covers. Report a constant instead.
      return jnp.zeros((), dtype=jnp.int32)
    loss_weights = batch.get("targets_loss_mask")
    if loss_weights is None:
      loss_weights = batch["targets_segmentation"]
    return jnp.sum(loss_weights != 0)

  @override
  def eval_loss_is_preaveraged(self) -> bool:
    """Whether the configured objective supplies a preaveraged eval loss."""
    return getattr(self.config, "training_objective", "causal_lm") == "block_diffusion"


class SFTDataHooks(BaseDataHooks):
  """Data hooks for SFT.

  Under `use_dp_sft`, training batches are not those of the standard input pipeline: each one is a Poisson draw of
  `dp_sampler` (a `dp_sft_data.DPPoissonBatchIterator`, `None` without DP), the batch selection that the privacy
  accounting of `dp_plan` assumes. The trainer has to give the sampler a secret key before the first batch
  (`dp_sampler.set_secret_key`) and to checkpoint `dp_sampler.get_state()`.
  """

  def __init__(self, config, mesh, goodput_recorder, dp_plan=None, dp_calibration=None):
    """Initializes the data hooks.

    Args:
      config: MaxText configuration.
      mesh: Device mesh of the training step.
      goodput_recorder: Optional goodput recorder.
      dp_plan: With `use_dp_sft`, the `DPExecutionPlan` from `dp_sft.build_dp_sft_execution_plan`.
      dp_calibration: With `use_dp_sft`, the `MaxTextDPCalibration` returned with that plan.
    """
    self.dp_sampler = None
    if not config.use_dp_sft:
      super().__init__(config, mesh, goodput_recorder, reorder_batches=True)
      return

    if dp_plan is None or dp_calibration is None:
      raise ValueError("use_dp_sft=True requires the dp_plan and dp_calibration of dp_sft.build_dp_sft_execution_plan.")
    if config.eval_interval > 0:
      raise ValueError("Evaluation is not supported yet when use_dp_sft=True; set eval_interval=-1.")
    if max_utils.reordered_cp_size(config, mesh) > 1:
      raise ValueError(
          "Load-balanced context parallelism is not supported yet when use_dp_sft=True; set"
          " context_parallel_load_balance=False."
      )
    # No `super().__init__()`: it would build the standard, non-Poisson training pipeline over the private data.
    self.config = config
    self.dp_sampler = dp_sft_data.make_dp_sft_train_iterator(
        config, mesh, dp_plan.batch_selection_strategy, dp_calibration
    )
    self.train_data_iterator = self.dp_sampler
    self.eval_data_iterator = None
    self.train_batch = None
    self.eval_batch = None
    self._goodput_recorder = goodput_recorder

  @override
  def load_next_train_batch(self, train_ctx: peft_trainer.PeftTrainer):
    """Loads the next batch of data for training."""
    if self.dp_sampler is None:
      return super().load_next_train_batch(train_ctx)
    with goodput.maybe_record_goodput(self._goodput_recorder, goodput.GoodputEvent.DATA_LOADING):
      # The sampler stops after the number of steps the privacy accounting covers, which ends training.
      self.train_batch = next(self.dp_sampler, None)
    if self.train_batch is None:
      max_logging.log("DP training data exhausted: every step covered by the privacy accounting has been drawn.")
    return self.train_batch
