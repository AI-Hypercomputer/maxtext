# Copyright 2023–2027 Google LLC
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

"""Compatibility alias exporting `RLTrainingEngine` as `MaxTextTrainingEngine`."""

from maxtext.training_engine import engine_kernels
from maxtext.training_engine import engine_types
from maxtext.training_engine import rl_engine

EMPTY_METRICS_BUFFER_ID = engine_types.EMPTY_METRICS_BUFFER_ID
KERNEL_NAMES = engine_types.KERNEL_NAMES
MaxTextTrainingEngine = rl_engine.RLTrainingEngine

# Compatibility alias for external callers still importing from `maxtext_engine`.
_split_static_and_dynamic = engine_kernels.split_static_and_dynamic

__all__ = [
    "EMPTY_METRICS_BUFFER_ID",
    "KERNEL_NAMES",
    "MaxTextTrainingEngine",
]
