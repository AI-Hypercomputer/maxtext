# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pre-training specialization of `BaseTrainingEngine`."""

from __future__ import annotations

from maxtext.training_engine import base_engine


class PreTrainingEngine(base_engine.BaseTrainingEngine):  # pylint: disable=abstract-method
  """Pre-training engine built on `BaseTrainingEngine`.

  Inherits the full step-level public API from `BaseTrainingEngine` (`from_configs`,
  `compile`, `compile_kernels`, `fwd_bwd`, `update`, `eval_context`, `eval_step`,
  `fwd_only`, `save_checkpoint`, `restore_checkpoint`, `close`, and state/accumulation
  properties).
  """
