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

"""Compatibility alias re-exporting `base_engine_compile` as `maxtext_engine_compile`."""

from absl import app
from maxtext.training_engine import base_engine_compile

AbstractMaxTextEngine = base_engine_compile.AbstractMaxTextEngine
HLO_DUMP_DEFAULTS = base_engine_compile.HLO_DUMP_DEFAULTS
KERNEL_NAMES = base_engine_compile.KERNEL_NAMES
compile_engine = base_engine_compile.compile_engine
compile_engine_kernels = base_engine_compile.compile_engine_kernels
get_shaped_micro_batch = base_engine_compile.get_shaped_micro_batch
kernel_save_path = base_engine_compile.kernel_save_path
main = base_engine_compile.main
with_engine_hlo_dump_defaults = base_engine_compile.with_engine_hlo_dump_defaults

__all__ = [
    "AbstractMaxTextEngine",
    "HLO_DUMP_DEFAULTS",
    "KERNEL_NAMES",
    "compile_engine",
    "compile_engine_kernels",
    "get_shaped_micro_batch",
    "kernel_save_path",
    "main",
    "with_engine_hlo_dump_defaults",
]

if __name__ == "__main__":
  app.run(main)
