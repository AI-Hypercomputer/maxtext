# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Muir linear attention reference, chunkwise, and Pallas TPU kernels."""

from maxtext.kernels.muir.dispatch import Implementation
from maxtext.kernels.muir.dispatch import muir_attention
from maxtext.kernels.muir.dispatch import muir_chunkwise
from maxtext.kernels.muir.jax_chunkwise import muir_jax_chunkwise
from maxtext.kernels.muir.jax_sequential import apply_output_epilogue
from maxtext.kernels.muir.jax_sequential import l2_normalize
from maxtext.kernels.muir.jax_sequential import muir_jax_sequential
from maxtext.kernels.muir.jax_sequential import muir_jax_sequential_premerged
from maxtext.kernels.muir.pl_chunkwise import muir_pl_chunkwise

__all__ = [
    "Implementation",
    "apply_output_epilogue",
    "l2_normalize",
    "muir_attention",
    "muir_chunkwise",
    "muir_jax_chunkwise",
    "muir_jax_sequential",
    "muir_jax_sequential_premerged",
    "muir_pl_chunkwise",
]
