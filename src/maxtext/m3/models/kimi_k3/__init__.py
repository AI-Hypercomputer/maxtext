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

"""Kimi-K3 model family for MaxText m3."""

from maxtext.m3.models.kimi_k3.kimi_k3_config import KimiK3Config
from maxtext.m3.models.kimi_k3.kimi_k3_flops import calculate_kimi_k3_tflops_per_device
from maxtext.m3.models.kimi_k3.modeling_kimi_k3 import (
    AttnResBuffer,
    KIMI_K3_MESH_AXES,
    KimiCarry,
    KimiK3CycleBlock,
    KimiK3Decoder,
    KimiK3DecoderLayer,
    KimiK3DeltaAttention,
    KimiK3DenseMLP,
    KimiK3LatentMoE,
    KimiK3MLAAttention,
    KimiK3Model,
    KimiK3RoutedExperts,
    KimiK3Router,
    KimiK3Sharding,
    KimiK3ShortConv1d,
    RouterBias,
    create_kimi_k3_model,
)

__all__ = [
    "AttnResBuffer",
    "KIMI_K3_MESH_AXES",
    "KimiCarry",
    "KimiK3Config",
    "KimiK3CycleBlock",
    "KimiK3Decoder",
    "KimiK3DecoderLayer",
    "KimiK3DeltaAttention",
    "KimiK3DenseMLP",
    "KimiK3LatentMoE",
    "KimiK3MLAAttention",
    "KimiK3Model",
    "KimiK3RoutedExperts",
    "KimiK3Router",
    "KimiK3Sharding",
    "KimiK3ShortConv1d",
    "RouterBias",
    "calculate_kimi_k3_tflops_per_device",
    "create_kimi_k3_model",
]
