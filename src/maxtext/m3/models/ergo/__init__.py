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

"""Amazon Ergo pure-NNX model package for MaxText `m3`."""

from maxtext.m3.models.ergo.ergo_config import ErgoModelConfig
from maxtext.m3.models.ergo.modeling_ergo import accumulate_moe_lb_stats
from maxtext.m3.models.ergo.modeling_ergo import apply_ergo_rotary_pos_emb
from maxtext.m3.models.ergo.modeling_ergo import compute_ergo_inv_freq
from maxtext.m3.models.ergo.modeling_ergo import compute_ergo_rope_tables
from maxtext.m3.models.ergo.modeling_ergo import create_ergo_model
from maxtext.m3.models.ergo.modeling_ergo import ErgoAttention
from maxtext.m3.models.ergo.modeling_ergo import ErgoConfig
from maxtext.m3.models.ergo.modeling_ergo import ErgoDecoderLayer
from maxtext.m3.models.ergo.modeling_ergo import ErgoExperts
from maxtext.m3.models.ergo.modeling_ergo import ErgoForCausalLM
from maxtext.m3.models.ergo.modeling_ergo import ErgoKVCache
from maxtext.m3.models.ergo.modeling_ergo import ErgoMLP
from maxtext.m3.models.ergo.modeling_ergo import ErgoMoE
from maxtext.m3.models.ergo.modeling_ergo import ErgoModel
from maxtext.m3.models.ergo.modeling_ergo import ErgoOutput
from maxtext.m3.models.ergo.modeling_ergo import ErgoResidualGate
from maxtext.m3.models.ergo.modeling_ergo import ErgoRMSNorm
from maxtext.m3.models.ergo.modeling_ergo import ErgoRouterBias
from maxtext.m3.models.ergo.modeling_ergo import ErgoSharedExpert
from maxtext.m3.models.ergo.modeling_ergo import ErgoSuperBlock
from maxtext.m3.models.ergo.modeling_ergo import ErgoSuperBlockCarry
from maxtext.m3.models.ergo.modeling_ergo import ErgoTopkRouter
from maxtext.m3.models.ergo.modeling_ergo import finalize_moe_lb_loss
from maxtext.m3.models.ergo.modeling_ergo import init_kv_cache
from maxtext.m3.models.ergo.modeling_ergo import init_moe_lb_stats
from maxtext.m3.models.ergo.modeling_ergo import rotate_half_interleaved
from maxtext.m3.models.ergo.utils_ergo import calculate_ergo_tflops_per_device
from maxtext.m3.models.ergo.utils_ergo import configure_ergo_engine
from maxtext.m3.models.ergo.utils_ergo import ergo_engine_loss_fn

__all__ = [
    "ErgoAttention",
    "ErgoConfig",
    "ErgoDecoderLayer",
    "ErgoExperts",
    "ErgoForCausalLM",
    "ErgoKVCache",
    "ErgoMLP",
    "ErgoMoE",
    "ErgoModel",
    "ErgoModelConfig",
    "ErgoOutput",
    "ErgoRMSNorm",
    "ErgoResidualGate",
    "ErgoRouterBias",
    "ErgoSharedExpert",
    "ErgoSuperBlock",
    "ErgoSuperBlockCarry",
    "ErgoTopkRouter",
    "accumulate_moe_lb_stats",
    "apply_ergo_rotary_pos_emb",
    "calculate_ergo_tflops_per_device",
    "compute_ergo_inv_freq",
    "compute_ergo_rope_tables",
    "configure_ergo_engine",
    "create_ergo_model",
    "ergo_engine_loss_fn",
    "finalize_moe_lb_loss",
    "init_kv_cache",
    "init_moe_lb_stats",
    "rotate_half_interleaved",
]
