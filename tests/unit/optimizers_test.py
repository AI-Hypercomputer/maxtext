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

"""Unit tests for all optimizers."""

import os
import re
from types import SimpleNamespace  # pylint: disable=no-name-in-module
from typing import NamedTuple
from unittest.mock import MagicMock, patch

from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.common.common_types import UntrainableParam, freeze_module
from maxtext.configs import pyconfig
from maxtext.layers import encoders
from maxtext.optimizers import optimizers
from maxtext.optimizers.muon import ShardedMuonDimensionNumbers as smdn
from maxtext.utils import maxtext_utils, model_creation_utils, muon_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
from optax.contrib._muon import MuonDimensionNumbers as mdn

# MLA without Q-LoRA (q_lora_rank=0, e.g. deepseek3-test with q_lora_rank=0 override)
_DEEPSEEK2_ATTENTION = {
    "self_attention": {
        "kv_norm": {"scale": None},
        "wkv_a": {"kernel": mdn((0,), (-1,))},
        "wkv_b": {"kernel": mdn((0,), (-2, -1))},
        "out": {"kernel": mdn((0, -2), (-1,))},
        "query": {"kernel": mdn((0,), (-2, -1))},  # ds2
    },
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
}

DEEPSEEK2_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "dense_layers": {
                "mlp": {
                    "wi_0": {"kernel": mdn((0,), (-1,))},
                    "wi_1": {"kernel": mdn((0,), (-1,))},
                    "wo": {"kernel": mdn((0,), (-1,))},
                },
                **_DEEPSEEK2_ATTENTION,
            },
            "logits_dense": {"kernel": None},
            "moe_layers": {
                "DeepSeekMoeBlock_0": {
                    "MoeBlock_0": {
                        "wi_0": mdn((-2,), (-1,)),
                        "wi_1": mdn((-2,), (-1,)),
                        "wo": mdn((-2,), (-1,)),
                        "gate": {"kernel": mdn((0,), (-1,))},  # ds2
                    },
                    "shared_experts": {
                        "wi_0": {"kernel": mdn((0,), (-1,))},
                        "wi_1": {"kernel": mdn((0,), (-1,))},
                        "wo": {"kernel": mdn((0,), (-1,))},
                    },
                },
                **_DEEPSEEK2_ATTENTION,
            },
        },
        "token_embedder": {"embedding": None},
    }
}


# deepseek3
_DEEPSEEK3_ATTENTION = {
    "self_attention": {
        "kv_norm": {"scale": None},
        "wkv_a": {"kernel": mdn((0,), (-1,))},
        "wkv_b": {"kernel": mdn((0,), (-2, -1))},
        "out": {"kernel": mdn((0, -2), (-1,))},
        "q_norm": {"scale": None},  # ds3
        "wq_a": {"kernel": mdn((0,), (-1,))},  # ds3
        "wq_b": {"kernel": mdn((0,), (-2, -1))},  # ds3
    },
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
}

DEEPSEEK3_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "dense_layers": {
                "mlp": {
                    "wi_0": {"kernel": mdn((0,), (-1,))},
                    "wi_1": {"kernel": mdn((0,), (-1,))},
                    "wo": {"kernel": mdn((0,), (-1,))},
                },
                **_DEEPSEEK3_ATTENTION,
            },
            "logits_dense": {"kernel": None},
            "moe_layers": {
                "DeepSeekMoeBlock_0": {
                    "MoeBlock_0": {
                        "wi_0": mdn((-2,), (-1,)),
                        "wi_1": mdn((-2,), (-1,)),
                        "wo": mdn((-2,), (-1,)),
                        "gate": {"kernel": mdn((0,), (-1,))},  # ds3
                    },
                    "shared_experts": {
                        "wi_0": {"kernel": mdn((0,), (-1,))},
                        "wi_1": {"kernel": mdn((0,), (-1,))},
                        "wo": {"kernel": mdn((0,), (-1,))},
                    },
                },
                **_DEEPSEEK3_ATTENTION,
            },
        },
        "token_embedder": {"embedding": None},
    }
}

# gemma3
_GEMMA3_LAYER = {
    "mlp": {
        "wi_0": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wi_1": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wo": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    },
    "post_ffw_norm": {"scale": None},
    "pre_ffw_norm": {"scale": None},
    "self_attention": {
        "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "out": {"kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,))},
        "key_norm": {"scale": None},
        "query_norm": {"scale": None},
    },
    "post_self_attention_norm": {"scale": None},
    "pre_self_attention_norm": {"scale": None},
}

GEMMA3_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {f"layers_{i}": _GEMMA3_LAYER for i in range(6)},
            "layers_remainder": {f"layers_{i}": _GEMMA3_LAYER for i in range(4)},
        },
        "token_embedder": {"embedding": None},
    }
}


# llama2 (also llama3)
LLAMA2_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "mlp": {
                    "wi_0": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                    "wi_1": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                    "wo": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                },
                "self_attention": {
                    "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "out": {"kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,))},
                },
                "post_self_attention_layer_norm": {"scale": None},
                "pre_self_attention_layer_norm": {"scale": None},
            },
            "logits_dense": {"kernel": None},
        },
        "token_embedder": {"embedding": None},
    }
}


# qwen3, specific: logits_via_embedding=True
# applicable: qwen3-0.6b, qwen3-4b, but not: qwen3-8b, qwen3-14b (logits_via_embedding=False)
QWEN3_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "mlp": {
                    "wi_0": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                    "wi_1": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                    "wo": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                },
                "self_attention": {
                    "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "out": {"kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,))},
                    "key_norm": {"scale": None},
                    "query_norm": {"scale": None},
                },
                "post_self_attention_layer_norm": {"scale": None},
                "pre_self_attention_layer_norm": {"scale": None},
            },
        },
        "token_embedder": {"embedding": None},
    }
}

# qwen3 MoE (e.g. qwen3-30b-a3b)
QWEN3_MOE_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "moe_block": {
                    "gate": {"kernel": mdn((0,), (-1,))},
                    "wi_0": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                    "wi_1": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                    "wo": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                },
                "post_self_attention_layer_norm": {"scale": None},
                "pre_self_attention_layer_norm": {"scale": None},
                "self_attention": {
                    "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "out": {"kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,))},
                    "key_norm": {"scale": None},
                    "query_norm": {"scale": None},
                },
            },
            "logits_dense": {"kernel": None},
        },
        "token_embedder": {"embedding": None},
    }
}


# qwen3 custom MoE (e.g. qwen3-custom-30b-a3b)
QWEN3_CUSTOM_MOE_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "latent_norm": {"scale": None},
                "layer_up_projection": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
                "moe_block": {
                    "gate": {"kernel": mdn((0,), (-1,))},
                    "wi_0": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                    "wi_1": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                    "wo": mdn(reduction_axis=(-2,), output_axis=(-1,)),
                },
                "post_self_attention_layer_norm": {"scale": None},
                "pre_self_attention_layer_norm": {"scale": None},
                "self_attention": {
                    "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
                    "out": {"kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,))},
                    "key_norm": {"scale": None},
                    "query_norm": {"scale": None},
                },
            },
            "logits_dense": {"kernel": None},
        },
        "token_embedder": {"embedding": None},
    }
}


# qwen3-next (e.g. qwen3-next-80b-a3b)
_QWEN3_NEXT_MLP = {
    "routed_experts": {
        "gate": {"kernel": mdn((0,), (-1,))},
        "wi_0": mdn(reduction_axis=(-2,), output_axis=(-1,)),
        "wi_1": mdn(reduction_axis=(-2,), output_axis=(-1,)),
        "wo": mdn(reduction_axis=(-2,), output_axis=(-1,)),
    },
    "shared_expert": {
        "wi_0": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wi_1": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wo": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    },
    "shared_expert_gate": {"kernel": None},
}

_QWEN3_NEXT_GDN_ATTENTION = {
    "A_log": None,
    "conv1d": {"kernel": None},
    "dt_bias": None,
    "in_proj_ba": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "in_proj_qkvz": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "norm": {"rms_norm": {"scale": None}},
    "out_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
}

_QWEN3_NEXT_FULL_ATTENTION = {
    "attention": {
        "query": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "key": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "value": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
        "out": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "key_norm": {"scale": None},
        "query_norm": {"scale": None},
    },
}

_QWEN3_NEXT_GDN_LAYER = {
    "attention": _QWEN3_NEXT_GDN_ATTENTION,
    "input_layernorm": {"scale": None},
    "mlp": _QWEN3_NEXT_MLP,
    "post_attention_layernorm": {"scale": None},
}

_QWEN3_NEXT_FULL_ATTN_LAYER = {
    "attention": _QWEN3_NEXT_FULL_ATTENTION,
    "input_layernorm": {"scale": None},
    "mlp": _QWEN3_NEXT_MLP,
    "post_attention_layernorm": {"scale": None},
}

# A scanned Qwen3-Next block covers one `inhomogeneous_layer_cycle_interval` period: the
# linear-attention layers are homogeneous and stacked into `local_layers`, and the single
# trailing full-attention layer is `global_layer`. The dimension numbers themselves are
# unchanged by that stacking -- `transform_logic` keys off the parameter path, and the scan
# axes go in at `param_scan_axis`, which shifts neither axis 0 nor the negative axes.
QWEN3_NEXT_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "local_layers": _QWEN3_NEXT_GDN_LAYER,
                "global_layer": _QWEN3_NEXT_FULL_ATTN_LAYER,
            },
            "logits_dense": {"kernel": None},
        },
        "token_embedder": {"embedding": None},
    }
}


# gpt-oss (e.g. gpt-oss-20b)
_GPT_OSS_ATTENTION = {
    "query": {
        "kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1)),
        "bias": None,
    },
    "key": {
        "kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1)),
        "bias": None,
    },
    "value": {
        "kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1)),
        "bias": None,
    },
    "out": {
        "kernel": mdn(reduction_axis=(0, -2), output_axis=(-1,)),
        "bias": None,
    },
    "sinks": None,
}

_GPT_OSS_MLP = {
    "gate": {"kernel": mdn((0,), (-1,)), "bias": None},
    "wi_0": mdn(reduction_axis=(-2,), output_axis=(-1,)),
    "wi_0_bias": None,
    "wi_1": mdn(reduction_axis=(-2,), output_axis=(-1,)),
    "wi_1_bias": None,
    "wo": mdn(reduction_axis=(-2,), output_axis=(-1,)),
    "wo_bias": None,
}

_GPT_OSS_LAYER = {
    "GptOssAttention": _GPT_OSS_ATTENTION,
    "GptOssMlp": _GPT_OSS_MLP,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
}

GPT_OSS_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "layers": {
                "layers_0": _GPT_OSS_LAYER,
                "layers_1": _GPT_OSS_LAYER,
            },
            "logits_dense": {"kernel": None},
        },
        "token_embedder": {"embedding": None},
    }
}


# deepseek4 building blocks
_DEEPSEEK4_MHC = {
    "mhc_norm": {"scale": None},
    "post_alpha": mdn(reduction_axis=(0,), output_axis=(-1,)),
    "post_alpha_scale": None,
    "post_beta": None,
    "pre_alpha": mdn(reduction_axis=(0,), output_axis=(-1,)),
    "pre_alpha_scale": None,
    "pre_beta": None,
    "res_alpha": mdn(reduction_axis=(0,), output_axis=(-1,)),
    "res_alpha_scale": None,
    "res_beta": None,
}

_DEEPSEEK4_MLP = {
    "MoeBlock_0": {
        "gate": {"kernel": mdn((0,), (-1,))},
        "wi_0": mdn(reduction_axis=(-2,), output_axis=(-1,)),
        "wi_1": mdn(reduction_axis=(-2,), output_axis=(-1,)),
        "wo": mdn(reduction_axis=(-2,), output_axis=(-1,)),
    },
    "shared_experts": {
        "wi_0": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wi_1": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "wo": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    },
}

_DEEPSEEK4_MLP_SCANNED = _DEEPSEEK4_MLP

_DEEPSEEK4_ATTN_BASIC = {
    "kv_norm": {"scale": None},
    "o_a_proj": {"kernel": mdn(reduction_axis=(-2,), output_axis=(-1,))},
    "o_b_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "q_norm": {"scale": None},
    "sinks": None,
    "wkv": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
    "wq_a": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "wq_b": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
}

_DEEPSEEK4_ATTN_CSA = {
    "csa_compressor": {
        "gate_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "indexer": {
            "gate_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
            "kv_norm": {"scale": None},
            "kv_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
            "position_bias": mdn(reduction_axis=(0,), output_axis=(-1,)),
            "q_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
            "weights_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        },
        "kv_norm": {"scale": None},
        "kv_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "position_bias": mdn(reduction_axis=(0,), output_axis=(-1,)),
    },
    "kv_norm": {"scale": None},
    "o_a_proj": {"kernel": mdn(reduction_axis=(-2,), output_axis=(-1,))},
    "o_b_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "q_norm": {"scale": None},
    "sinks": None,
    "wkv": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
    "wq_a": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "wq_b": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
}

_DEEPSEEK4_ATTN_HCA = {
    "hca_compressor": {
        "gate_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "kv_norm": {"scale": None},
        "kv_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
        "position_bias": mdn(reduction_axis=(0,), output_axis=(-1,)),
    },
    "kv_norm": {"scale": None},
    "o_a_proj": {"kernel": mdn(reduction_axis=(-2,), output_axis=(-1,))},
    "o_b_proj": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "q_norm": {"scale": None},
    "sinks": None,
    "wkv": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
    "wq_a": {"kernel": mdn(reduction_axis=(0,), output_axis=(-1,))},
    "wq_b": {"kernel": mdn(reduction_axis=(0,), output_axis=(-2, -1))},
}

_DEEPSEEK4_LAYER_BASIC = {
    "mhc_attention": _DEEPSEEK4_MHC,
    "mhc_mlp": _DEEPSEEK4_MHC,
    "mlp": _DEEPSEEK4_MLP,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
    "self_attention": _DEEPSEEK4_ATTN_BASIC,
}

_DEEPSEEK4_LAYER_CSA_PREFIX = {
    "mhc_attention": _DEEPSEEK4_MHC,
    "mhc_mlp": _DEEPSEEK4_MHC,
    "mlp": _DEEPSEEK4_MLP,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
    "self_attention": _DEEPSEEK4_ATTN_CSA,
}

_DEEPSEEK4_LAYER_CSA_SCANNED = {
    "mhc_attention": _DEEPSEEK4_MHC,
    "mhc_mlp": _DEEPSEEK4_MHC,
    "mlp": _DEEPSEEK4_MLP_SCANNED,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
    "self_attention": _DEEPSEEK4_ATTN_CSA,
}

_DEEPSEEK4_LAYER_HCA_SCANNED = {
    "mhc_attention": _DEEPSEEK4_MHC,
    "mhc_mlp": _DEEPSEEK4_MHC,
    "mlp": _DEEPSEEK4_MLP_SCANNED,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
    "self_attention": _DEEPSEEK4_ATTN_HCA,
}

DEEPSEEK4_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "hc_head": {
                "hc_base": None,
                "hc_fn": mdn(reduction_axis=(0,), output_axis=(-1,)),
                "hc_scale": None,
            },
            "layers_0": _DEEPSEEK4_LAYER_BASIC,
            "layers_1": _DEEPSEEK4_LAYER_BASIC,
            "layers_2": _DEEPSEEK4_LAYER_CSA_PREFIX,
            "logits_dense": {"kernel": None},
            "scanned_blocks": {
                "layers_0": _DEEPSEEK4_LAYER_HCA_SCANNED,
                "layers_1": _DEEPSEEK4_LAYER_CSA_SCANNED,
            },
        },
        "token_embedder": {"embedding": None},
    }
}

_DEEPSEEK4_LAYER_HCA_PREFIX = {
    "mhc_attention": _DEEPSEEK4_MHC,
    "mhc_mlp": _DEEPSEEK4_MHC,
    "mlp": _DEEPSEEK4_MLP,
    "post_self_attention_layer_norm": {"scale": None},
    "pre_self_attention_layer_norm": {"scale": None},
    "self_attention": _DEEPSEEK4_ATTN_HCA,
}

DEEPSEEK4_1600B_DIMENSION_NUMBER = {
    "params": {
        "decoder": {
            "decoder_norm": {"scale": None},
            "hc_head": {
                "hc_base": None,
                "hc_fn": mdn(reduction_axis=(0,), output_axis=(-1,)),
                "hc_scale": None,
            },
            "layers_0": _DEEPSEEK4_LAYER_HCA_PREFIX,
            "layers_1": _DEEPSEEK4_LAYER_HCA_PREFIX,
            "layers_2": _DEEPSEEK4_LAYER_CSA_PREFIX,
            "logits_dense": {"kernel": None},
            "scanned_blocks": {
                "layers_0": _DEEPSEEK4_LAYER_HCA_SCANNED,
                "layers_1": _DEEPSEEK4_LAYER_CSA_SCANNED,
            },
        },
        "token_embedder": {"embedding": None},
    }
}


class MuonDimensionTest(parameterized.TestCase):
  """Unit tests for Muon dimension number generation.

  This suite verifies that the automatically generated Muon dimension numbers
  for various models match their hardcoded reference values, written for the
  `param_scan_axis=1` layout where they coincide with `transform_logic`'s
  feature-axis view (see `muon_utils_test.TestScannedLayoutDimensionNumbers`
  for other scan axes).
  """

  @parameterized.named_parameters(
      ("deepseek3-test", "deepseek3-test", DEEPSEEK3_DIMENSION_NUMBER),
      ("deepseek3-671b", "deepseek3-671b", DEEPSEEK3_DIMENSION_NUMBER),
      ("deepseek4-284b", "deepseek4-284b", DEEPSEEK4_DIMENSION_NUMBER),
      ("deepseek4-1600b", "deepseek4-1600b", DEEPSEEK4_1600B_DIMENSION_NUMBER),
      ("kimi-k2-1t", "kimi-k2-1t", DEEPSEEK3_DIMENSION_NUMBER),
      ("llama3.1-8b", "llama3.1-8b", LLAMA2_DIMENSION_NUMBER),
      ("llama3.3-70b", "llama3.3-70b", LLAMA2_DIMENSION_NUMBER),
      ("gemma3-4b", "gemma3-4b", GEMMA3_DIMENSION_NUMBER),
      ("qwen3-0.6b", "qwen3-0.6b", QWEN3_DIMENSION_NUMBER),
      ("qwen3-30b-a3b", "qwen3-30b-a3b", QWEN3_MOE_DIMENSION_NUMBER),
      ("qwen3-custom-30b-a3b", "qwen3-custom-30b-a3b", QWEN3_CUSTOM_MOE_DIMENSION_NUMBER),
      ("qwen3-next-80b-a3b", "qwen3-next-80b-a3b", QWEN3_NEXT_DIMENSION_NUMBER),
      ("gpt-oss-20b", "gpt-oss-20b", GPT_OSS_DIMENSION_NUMBER),
  )
  def test_model_integration(self, model_name, expected_output):
    """
    Initializes the specified MaxText model and asserts that the generated
    Muon dimension numbers match the hardcoded reference.
    """
    actual_output = muon_utils.get_model_mdn(model_name, scan_layers=True, param_scan_axis=1)
    self.assertEqual(actual_output, expected_output)

  def test_deepseek_no_q_lora_mdn(self):
    """Verifies Muon dimension numbers on the MLA q_lora_rank=0 (direct query projection) path."""
    cfg = pyconfig.initialize(
        [
            None,
            get_test_config_path(),
            "model_name=deepseek3-test",
            "override_model_config=True",
            "q_lora_rank=0",
            "scan_layers=True",
            "param_scan_axis=1",
            "attention=dot_product",
            "skip_jax_distributed_system=True",
        ]
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = jax.sharding.Mesh(devices_array, cfg.mesh_axes)
    _, model = model_creation_utils.create_nnx_abstract_model(cfg, mesh)
    mdn_tree = muon_utils.get_muon_weight_dimension_numbers(model, cfg)
    self.assertEqual({"params": nnx.to_pure_dict(mdn_tree)}, DEEPSEEK2_DIMENSION_NUMBER)


class AdamWMaskTest(parameterized.TestCase):
  """Tests for the AdamW mask functionality"""

  def test_get_adamw_mask_with_empty_mask(self):
    """Directly test the get_adamw_mask function with empty list"""
    # Case 1: No mask in config (empty list)
    argv = ["", get_test_config_path(), "run_name=test", "adamw_mask=[]"]
    config = pyconfig.initialize(argv)
    mask_fn = optimizers.get_adamw_mask(config)
    self.assertIsNone(mask_fn)

  def test_get_adamw_mask_with_valid_mask(self):
    """Directly test the get_adamw_mask function with valid mask"""
    # Case 2: Mask in config
    argv = ["", get_test_config_path(), "run_name=test", "adamw_mask=['bias', '.*norm', '.*ln.*']"]
    config = pyconfig.initialize(argv)
    mask_fn = optimizers.get_adamw_mask(config)
    self.assertTrue(callable(mask_fn))

    params = {"layer1": {"kernel": 1, "bias": 2}, "layer2": {"layer_norm": {"scale": 3}}, "layer3": {"ln": {"scale": 4}}}
    mask = mask_fn(params)
    self.assertTrue(mask["layer1"]["kernel"])
    self.assertFalse(mask["layer1"]["bias"])
    self.assertFalse(mask["layer2"]["layer_norm"]["scale"])
    self.assertFalse(mask["layer3"]["ln"]["scale"])

  def test_get_adamw_mask_with_invalid_mask(self):
    """Test that an invalid regex in the mask config raises an error when used"""
    # Create a config with an invalid regex (unbalanced bracket)
    argv = ["", get_test_config_path(), "run_name=test", "adamw_mask=['[']"]
    config = pyconfig.initialize(argv)

    # Applying the mask should raise re.error due to the invalid regex
    with self.assertRaises(re.error):
      optimizers.get_adamw_mask(config)

  def test_get_adamw_mask_with_getattrkey(self):
    """Test that get_adamw_mask correctly handles GetAttrKey (e.g. from NamedTuples)"""

    class MyParams(NamedTuple):
      kernel: jax.Array
      bias: jax.Array

    argv = ["", get_test_config_path(), "run_name=test", "adamw_mask=['bias']"]
    config = pyconfig.initialize(argv)
    mask_fn = optimizers.get_adamw_mask(config)

    params = MyParams(kernel=jax.numpy.ones((2, 2)), bias=jax.numpy.zeros((2,)))
    mask = mask_fn(params)

    self.assertTrue(mask.kernel)
    self.assertFalse(mask.bias)

  @parameterized.named_parameters(
      ("adamw", "adamw", optimizers.optax, "adamw"),
      ("adam_pax", "adam_pax", optimizers, "adam_pax"),
      ("adam_pax_low_memory", "adam_pax_low_memory", optimizers, "adam_pax_low_memory"),
  )
  def test_optimizer_with_mask(self, opt_type, mock_target, mock_attr):
    """Test that optimizer receives the mask function from config and it works as expected"""
    # Create a config with a mask list including regex
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "adamw_mask=['bias', 'layer_norm', 'layer1/.*kernel']",
        f"opt_type={opt_type}",
        "scan_layers=False",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)

    with patch.object(mock_target, mock_attr) as mock_opt:
      # Call get_optimizer
      optimizers.get_optimizer(config, learning_rate_schedule)

      # Check that optimizer was called with a mask function
      mock_opt.assert_called_once()
      _, kwargs = mock_opt.call_args
      mask_fn = kwargs["mask"]

      # Verify that mask_fn is not None
      self.assertIsNotNone(mask_fn)

      # Test the behavior of mask_fn
      params = {"layer1": {"kernel": 1, "bias": 2}, "layer2": {"layer_norm": {"scale": 3}}, "layer3": [4, 5]}

      mask = mask_fn(params)

      # kernel in layer1 should be False because of 'layer1/.*kernel'
      self.assertFalse(mask["layer1"]["kernel"])
      # bias in layer1 should be False because of 'bias'
      self.assertFalse(mask["layer1"]["bias"])
      # layer_norm should be False because of 'layer_norm'
      self.assertFalse(mask["layer2"]["layer_norm"]["scale"])
      # layer3 elements should be True
      self.assertTrue(mask["layer3"][0])
      self.assertTrue(mask["layer3"][1])

  @parameterized.named_parameters(
      ("adamw", "adamw", optimizers.optax, "adamw"),
      ("adam_pax", "adam_pax", optimizers, "adam_pax"),
      ("adam_pax_low_memory", "adam_pax_low_memory", optimizers, "adam_pax_low_memory"),
  )
  def test_optimizer_without_mask(self, opt_type, mock_target, mock_attr):
    """Test that optimizer receives None for mask when config is empty"""
    argv = ["", get_test_config_path(), "run_name=test", f"opt_type={opt_type}", "scan_layers=False"]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)

    with patch.object(mock_target, mock_attr) as mock_opt:
      # Call get_optimizer
      optimizers.get_optimizer(config, learning_rate_schedule)

      # Check that optimizer was called with mask=None
      mock_opt.assert_called_once()
      _, kwargs = mock_opt.call_args
      self.assertIsNone(kwargs["mask"])


class AdamPaxScalarLearningRateTest(parameterized.TestCase):
  """Cover both branches of adam_pax's callable-vs-scalar learning_rate_fn guard.

  adam_pax accepts either a callable schedule (the usual case) or a pre-evaluated
  scalar (when wrapped by optax.inject_hyperparams). Both must produce identical
  parameter updates for the same effective learning rate.
  """

  def test_adam_pax_callable_and_scalar_lr_produce_same_update(self):
    lr_value = 0.1
    params = {"w": jnp.ones((2,))}
    grads = {"w": jnp.ones((2,))}

    opt_callable = optimizers.adam_pax(
        learning_rate_fn=lambda step: lr_value,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
    )
    opt_scalar = optimizers.adam_pax(
        learning_rate_fn=jnp.array(lr_value),
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
    )
    state_c = opt_callable.init(params)
    state_s = opt_scalar.init(params)
    updates_c, _ = opt_callable.update(grads, state_c, params)
    updates_s, _ = opt_scalar.update(grads, state_s, params)

    self.assertTrue(jnp.allclose(updates_c["w"], updates_s["w"], rtol=1e-6))
    # Sanity: with positive grads + negative step_size, updates should be negative.
    self.assertLess(float(updates_c["w"][0]), 0.0)


class _LowMemoryToy(nnx.Module):
  """A bfloat16 kernel and scale for end-to-end `adam_pax_low_memory` tests through `nnx.Optimizer`."""

  def __init__(self):
    self.kernel = nnx.Param(jnp.ones((4, 8), jnp.bfloat16))
    self.scale = nnx.Param(jnp.ones((8,), jnp.bfloat16))


def _opt_state_leaves(optimizer):
  """Returns (keystr path, value) pairs of an `nnx.Optimizer`'s optimizer state."""
  pure = nnx.state(optimizer, nnx.OptState).to_pure_dict()
  return [(jax.tree_util.keystr(p), x) for p, x in jax.tree_util.tree_leaves_with_path(pure)]


def _checkpoint_config():
  """Minimal config with the fields checkpoint save/restore reads for an NNX run."""
  return SimpleNamespace(
      enable_diloco=False,
      enable_checkpointing=True,
      enable_continuous_checkpointing=False,
      enable_emergency_checkpoint=False,
      enable_multi_tier_checkpointing=False,
      enable_autocheckpoint=False,
      checkpoint_period=1,
      local_checkpoint_period=0,
      async_checkpointing=False,
      dataset_type="tfds",
      lora=None,
      checkpoint_storage_target_data_file_size_bytes=checkpointing.DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      elastic_enabled=False,
  )


class AdamPaxLowMemoryTest(parameterized.TestCase):
  """Tests for opt_type='adam_pax_low_memory' and its bf16 update rounding modes."""

  def _make_opt(self, update_rounding="nearest", lr=1e-3, beta1=0.0, weight_decay=0.0, epsilon=1e-8, epsilon_root=0.0):
    return optimizers.adam_pax_low_memory(
        learning_rate_fn=lambda step: lr,
        beta1=beta1,  # 0.0 uses the RMS-normalized gradient directly.
        epsilon=epsilon,
        epsilon_root=epsilon_root,
        weight_decay=weight_decay,
        update_rounding=update_rounding,
        stochastic_rounding_seed=0,
    )

  def _run(self, opt, params, grads, steps):
    state = opt.init(params)
    for _ in range(steps):
      updates, state = opt.update(grads, state, params)
      params = optax.apply_updates(params, updates)
    return params, state

  def test_state_size(self):
    params = {"w": jnp.ones((4, 8), jnp.bfloat16)}
    _, state = self._run(self._make_opt(), params, params, steps=1)
    # No per-parameter second moment: `nu` is a 0-d placeholder and `mu` has the params' shape and dtype.
    self.assertEqual(state.nu.shape, ())
    self.assertEqual(state.mu["w"].shape, (4, 8))
    self.assertEqual(state.mu["w"].dtype, jnp.bfloat16)

  def test_kahan_keeps_sub_ulp_updates(self):
    # lr * normalized_grad (1e-3) is far below half a bf16 ulp at 1.0 (~3.9e-3),
    # so round-to-nearest drops every update while Kahan accumulates them.
    params = {"w": jnp.ones((2, 4), jnp.bfloat16)}
    grads = {"w": -jnp.ones((2, 4), jnp.bfloat16)}
    steps = 100
    nearest, _ = self._run(self._make_opt("nearest"), params, grads, steps)
    kahan, _ = self._run(self._make_opt("kahan"), params, grads, steps)

    self.assertTrue(jnp.all(nearest["w"] == 1.0))
    expected = 1.0 + steps * 1e-3
    self.assertTrue(jnp.allclose(kahan["w"].astype(jnp.float32), expected, atol=8e-3))

  def test_stochastic_rounding_is_unbiased(self):
    params = {"w": jnp.ones((64, 64), jnp.bfloat16)}
    grads = {"w": -jnp.ones((64, 64), jnp.bfloat16)}
    steps = 20
    sr, _ = self._run(self._make_opt("stochastic"), params, grads, steps)
    mean = float(jnp.mean(sr["w"].astype(jnp.float32)))
    self.assertAlmostEqual(mean, 1.0 + steps * 1e-3, delta=2e-3)

  def test_zero_weights_with_zero_grads_stay_zero(self):
    # N:M-masked entries (zero weight, zero gradient) must remain exactly zero.
    params = {"w": jnp.array([[0.0, 1.0, 0.0, 1.0]], jnp.bfloat16)}
    grads = {"w": jnp.array([[0.0, -1.0, 0.0, -1.0]], jnp.bfloat16)}
    for rounding in ("nearest", "kahan", "stochastic"):
      out, _ = self._run(self._make_opt(rounding), params, grads, steps=5)
      self.assertEqual(float(out["w"][0, 0]), 0.0, rounding)
      self.assertEqual(float(out["w"][0, 2]), 0.0, rounding)

  def test_invalid_rounding_raises(self):
    with self.assertRaises(ValueError):
      self._make_opt("bogus")

  @parameterized.parameters("nearest", "kahan", "stochastic")
  def test_scalar_and_vector_params(self, rounding):
    # 0-d and 1-d params (e.g. scalars, norm scales) must not crash the RMS normalization.
    params = {"s": jnp.array(1.0, jnp.bfloat16), "v": jnp.ones((4,), jnp.bfloat16)}
    grads = {"s": jnp.array(-0.5, jnp.bfloat16), "v": -jnp.ones((4,), jnp.bfloat16)}
    out, _ = self._run(self._make_opt(rounding, lr=0.1), params, grads, steps=2)
    self.assertEqual(out["s"].shape, ())
    self.assertGreater(float(out["s"]), 1.0)
    self.assertTrue(jnp.all(out["v"] > 1.0))

  def test_kahan_residual_only_for_bf16_params(self):
    params = {"w": jnp.ones((4, 8), jnp.bfloat16), "b": jnp.ones((8,), jnp.float32)}
    state = self._make_opt("kahan").init(params)
    # bf16 params get a residual with their shape and dtype; others never use it and get a 0-d placeholder.
    self.assertEqual(state.nu["w"].shape, (4, 8))
    self.assertEqual(state.nu["w"].dtype, jnp.bfloat16)
    self.assertEqual(state.nu["b"].shape, ())
    _, state = self._run(self._make_opt("kahan"), params, params, steps=1)
    self.assertEqual(state.nu["w"].shape, (4, 8))
    self.assertEqual(state.nu["w"].dtype, jnp.bfloat16)

  def test_kahan_nnx_optimizer_under_mesh_with_sharded_float32_param(self):
    # nnx.Optimizer wraps each optimizer-state leaf with the metadata of the Variable it sits in. Under eager
    # sharding (jax.set_mesh) the 0-d Kahan placeholder of a non-bf16 param must not inherit that param's
    # rank-2 sharding, while a bf16 residual stays sharded like its param.
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))

    class Toy(nnx.Module):

      def __init__(self):
        self.w32 = nnx.Param(jnp.ones((4, 8), jnp.float32), out_sharding=("data", None))
        self.w16 = nnx.Param(jnp.ones((4, 8), jnp.bfloat16), out_sharding=("data", None))

    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      model = Toy()
      optimizer = nnx.Optimizer(model, self._make_opt("kahan"), wrt=nnx.Param)
      grads = jax.tree.map(lambda x: -jnp.ones(x.shape, jnp.float32), nnx.state(model, nnx.Param))
      nnx.jit(lambda m, o, g: o.update(m, g))(model, optimizer, grads)
    nu = {path: x for path, x in _opt_state_leaves(optimizer) if "nu" in path}
    self.assertEqual(sorted(x.shape for x in nu.values()), [(), (4, 8)])
    opt_variables = jax.tree_util.tree_leaves_with_path(
        nnx.state(optimizer, nnx.OptState), is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    residuals = [v for p, v in opt_variables if "nu" in jax.tree_util.keystr(p) and v.get_value().ndim]
    self.assertLen(residuals, 1)  # Only the bf16 param has a residual, and it keeps the param's sharding.
    self.assertEqual(residuals[0].get_value().dtype, jnp.bfloat16)
    self.assertEqual(tuple(residuals[0].get_metadata()["out_sharding"]), ("data", None))
    self.assertEqual(model.w32[...].dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(model.w32[...] > 1.0)))

  def test_kahan_nnx_optimizer_with_trainable_parameters_mask(self):
    # `trainable_parameters_mask` wraps the optimizer in `optax.multi_transform` / `optax.masked`, which replaces
    # frozen `nnx.Param` values with `optax.MaskedNode()` -> `nnx.Param(MaskedNode())`. Kahan init/update must keep
    # those slots as bare `optax.MaskedNode()` placeholders without crashing or inheriting sharding metadata.
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))

    class Toy(nnx.Module):

      def __init__(self):
        self.trainable = nnx.Param(jnp.ones((4, 8), jnp.bfloat16), out_sharding=("data", None))
        self.frozen = nnx.Param(jnp.ones((4, 8), jnp.bfloat16), out_sharding=("data", None))

    argv = [
        "",
        get_test_config_path(),
        "run_name=test_kahan_masked",
        "opt_type=adam_pax_low_memory",
        "bf16_update_rounding=kahan",
        "scan_layers=False",
        "weight_dtype=bfloat16",
        "learning_rate=1e-2",
        "warmup_steps_fraction=0.0",
        "trainable_parameters_mask=['.*trainable.*']",
    ]
    config = pyconfig.initialize(argv)
    lr_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      model = Toy()
      tx = optimizers.get_optimizer(config, lr_schedule, model=model)
      optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
      grads = jax.tree.map(lambda x: -jnp.ones(x.shape, jnp.float32), nnx.state(model, nnx.Param))
      nnx.jit(lambda m, o, g: o.update(m, g))(model, optimizer, grads)
    with self.subTest("trainable_updated_and_frozen_unchanged"):
      self.assertTrue(bool(jnp.all(model.trainable[...] > 1.0)))
      self.assertEqual(model.trainable[...].dtype, jnp.bfloat16)
      self.assertTrue(bool(jnp.all(model.frozen[...] == 1.0)))
    with self.subTest("only_trainable_has_kahan_residual"):
      nu_leaves = [x for path, x in _opt_state_leaves(optimizer) if "nu" in path]
      self.assertEqual([(x.shape, x.dtype) for x in nu_leaves], [((4, 8), jnp.bfloat16)])

  def test_rounding_requires_low_memory_opt_type(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax", "bf16_update_rounding=kahan"]
    with self.assertRaisesRegex(ValueError, "requires opt_type='adam_pax_low_memory'"):
      pyconfig.initialize(argv)

  def test_invalid_rounding_rejected_by_config(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "bf16_update_rounding=bogus"]
    with self.assertRaisesRegex(ValueError, "bf16_update_rounding"):
      pyconfig.initialize(argv)

  def test_get_optimizer(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "scan_layers=False"]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)
      mock_opt.assert_called_once()
      _, kwargs = mock_opt.call_args
      self.assertEqual(kwargs["beta1"], config.adam_b1)
      self.assertEqual(kwargs["weight_decay"], config.adam_weight_decay)

    opt = optimizers.get_optimizer(config, learning_rate_schedule)
    params = {"w": jnp.ones((2, 4), jnp.bfloat16)}
    state = opt.init(params)
    updates, new_state = opt.update(params, state, params)
    self.assertEqual(updates["w"].shape, (2, 4))
    self.assertEqual(int(new_state.count), 1)

  @parameterized.parameters("nearest", "kahan", "stochastic")
  def test_non_bf16_params_across_rounding_modes(self, rounding):
    params = {
        "w_bf16": jnp.ones((2, 4), jnp.bfloat16),
        "w_f32": jnp.ones((4,), jnp.float32),
    }
    grads = {
        "w_bf16": -jnp.ones((2, 4), jnp.bfloat16),
        "w_f32": -jnp.ones((4,), jnp.float32),
    }
    out, state = self._run(self._make_opt(rounding, lr=0.1), params, grads, steps=2)
    self.assertTrue(jnp.allclose(out["w_f32"], jnp.full((4,), 1.2, jnp.float32), atol=1e-5))
    self.assertEqual(out["w_f32"].dtype, jnp.float32)
    if rounding == "kahan":
      self.assertTrue(jnp.all(state.nu["w_f32"] == 0.0))

  def test_momentum_and_scalar_learning_rate(self):
    lr_value = 0.1
    params = {"w": jnp.array([[2.0, 2.0]], jnp.bfloat16)}
    grads_step0 = {"w": jnp.array([[1.0, 1.0]], jnp.bfloat16)}
    grads_step1 = {"w": jnp.array([[1.0, -1.0]], jnp.bfloat16)}

    opt_callable = optimizers.adam_pax_low_memory(
        learning_rate_fn=lambda step: lr_value,
        beta1=0.9,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
    )
    opt_scalar = optimizers.adam_pax_low_memory(
        learning_rate_fn=jnp.array(lr_value),
        beta1=0.9,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
    )
    state_c = opt_callable.init(params)
    state_s = opt_scalar.init(params)
    for grads in (grads_step0, grads_step1):
      updates_c, state_c = opt_callable.update(grads, state_c, params)
      updates_s, state_s = opt_scalar.update(grads, state_s, params)
      self.assertTrue(jnp.allclose(updates_c["w"], updates_s["w"], rtol=1e-6))
      self.assertTrue(jnp.allclose(state_c.mu["w"], state_s.mu["w"], rtol=1e-6))
    self.assertEqual(int(state_c.count), 2)
    # On step 1, the second column gradient flipped sign, but positive momentum from step 0 keeps mu[0, 1] > -1.
    self.assertGreater(float(state_c.mu["w"][0, 1]), -0.5)

  def test_weight_decay_and_mask(self):
    params = {
        "w": jnp.full((2, 2), 2.0, jnp.float32),
        "b": jnp.full((2,), 2.0, jnp.float32),
    }
    grads = {
        "w": jnp.ones((2, 2), jnp.float32),
        "b": jnp.ones((2,), jnp.float32),
    }

    def _step(weight_decay, mask=None):
      opt = optimizers.adam_pax_low_memory(
          learning_rate_fn=0.1,
          beta1=0.0,
          epsilon=1e-8,
          epsilon_root=0.0,
          weight_decay=weight_decay,
          mask=mask,
      )
      state = opt.init(params)
      updates, _ = opt.update(grads, state, params)
      return updates

    no_wd = _step(0.0)
    full_wd = _step(0.5, mask=None)
    callable_mask_wd = _step(0.5, mask=lambda p: {"w": True, "b": False})
    tree_mask_wd = _step(0.5, mask={"w": True, "b": False})

    # Weight decay adds -lr * wd * param = -0.1 * 0.5 * 2.0 = -0.1 to unmasked leaves.
    self.assertTrue(jnp.allclose(full_wd["w"], no_wd["w"] - 0.1, atol=1e-5))
    self.assertTrue(jnp.allclose(full_wd["b"], no_wd["b"] - 0.1, atol=1e-5))
    self.assertTrue(jnp.allclose(callable_mask_wd["w"], full_wd["w"], atol=1e-5))
    self.assertTrue(jnp.allclose(callable_mask_wd["b"], no_wd["b"], atol=1e-5))
    self.assertTrue(jnp.allclose(tree_mask_wd["w"], callable_mask_wd["w"], atol=1e-5))
    self.assertTrue(jnp.allclose(tree_mask_wd["b"], callable_mask_wd["b"], atol=1e-5))

  def test_params_required_only_for_weight_decay(self):
    params = {"w": jnp.ones((2,), jnp.bfloat16)}
    opt_nearest = self._make_opt()
    state = opt_nearest.init(params)
    updates, _ = opt_nearest.update(params, state)
    self.assertEqual(updates["w"].shape, (2,))

    opt_wd = self._make_opt(weight_decay=0.1)
    with self.assertRaises(AssertionError):
      opt_wd.update(params, opt_wd.init(params), params=None)

  @parameterized.parameters("kahan", "stochastic")
  def test_params_required_for_non_nearest_rounding(self, rounding):
    params = {"w": jnp.ones((2,), jnp.bfloat16)}
    opt = self._make_opt(rounding)
    with self.assertRaises(AssertionError):
      opt.update(params, opt.init(params), params=None)

  def test_stochastic_round_update_non_bf16_passthrough(self):
    # pylint: disable=protected-access
    # Covers the optimizers._stochastic_round_update early return:
    # When p.dtype != jnp.bfloat16, _stochastic_round_update bypasses the bf16
    # bitcast/noise path and returns (step_size * u).astype(u.dtype) directly.
    step_size = jnp.array(-0.05, dtype=jnp.float32)
    for dtype in (jnp.float32, jnp.float16):
      p = jnp.array([1.0, -2.5, 0.0, 4.25], dtype=dtype)
      u = jnp.array([0.25, -0.5, 0.0, 1.5], dtype=dtype)
      d_key0 = optimizers._stochastic_round_update(u, p, step_size, jax.random.PRNGKey(0))
      d_key1 = optimizers._stochastic_round_update(u, p, step_size, jax.random.PRNGKey(99))
      expected = (step_size * u).astype(dtype)
      self.assertEqual(d_key0.dtype, dtype)
      self.assertTrue(jnp.array_equal(d_key0, expected))
      # Non-bf16 updates must be completely deterministic and independent of the PRNG key.
      self.assertTrue(jnp.array_equal(d_key0, d_key1))

  def test_stochastic_round_update_bf16_exact_identity_and_sub_ulp_brackets(self):
    # pylint: disable=protected-access
    # Covers the optimizers._stochastic_round_update bf16 bit-manipulation body:
    # At p = 1.0 in bfloat16, 1 ULP is 2^-7 = 0.0078125. With step_size = -1.0 and
    # u = -2^-8 = -0.00390625 (exactly +0.5 ULP update), the exact fp32 target
    # new32 = 1.0 + 2^-8 sits halfway between adjacent bf16 values 1.0 and 1.0078125.
    # Adding 16-bit uniform noise to the fp32 uint32 bits and masking with 0xFFFF0000
    # rounds up to 1.0078125 (d = 2^-7) or down to 1.0 (d = 0.0) with probability 0.5.
    ulp = 2.0**-7
    p = jnp.ones((2048,), dtype=jnp.bfloat16)
    u = jnp.full((2048,), -0.5 * ulp, dtype=jnp.bfloat16)
    step_size = jnp.array(-1.0, dtype=jnp.float32)

    d = optimizers._stochastic_round_update(u, p, step_size, jax.random.PRNGKey(42))
    self.assertEqual(d.dtype, jnp.bfloat16)

    # Every update d must land in {0.0, ulp} so that p + d is in {1.0, 1.0 + ulp}.
    d_f32 = d.astype(jnp.float32)
    self.assertTrue(jnp.all((d_f32 == 0.0) | (d_f32 == ulp)))
    new_p_bf16 = p + d
    self.assertTrue(jnp.array_equal(new_p_bf16.astype(jnp.float32), p.astype(jnp.float32) + d_f32))

    # Both rounding brackets must be exercised with ~50% probability.
    frac_rounded_up = float(jnp.mean((d_f32 == ulp).astype(jnp.float32)))
    self.assertAlmostEqual(frac_rounded_up, 0.5, delta=0.05)

    # Zero bf16 weights with zero updates (0x00000000 in fp32) stay identically zero
    # after adding 16-bit noise (& 0xFFFF) and masking (& 0xFFFF0000).
    p_zero = jnp.zeros((64,), dtype=jnp.bfloat16)
    u_zero = jnp.zeros((64,), dtype=jnp.bfloat16)
    d_zero = optimizers._stochastic_round_update(u_zero, p_zero, step_size, jax.random.PRNGKey(7))
    self.assertTrue(jnp.all(d_zero == 0.0))

  def test_stochastic_round_update_matches_train_state_helper(self):
    # pylint: disable=protected-access
    # The bf16 delta reaches exactly the weight `train_state_nnx.stochastic_round_to` (the helper behind
    # param_update_stochastic_rounding) rounds the float32 target to, for the same key. Weights stay well above the
    # step size, where the bf16 delta is exact (see `_stochastic_round_update`).
    n = jax.random.normal(jax.random.PRNGKey(0), (4096,), jnp.float32)
    p = (jnp.sign(n) * (0.25 + jnp.abs(n))).astype(jnp.bfloat16)
    u = jax.random.normal(jax.random.PRNGKey(1), (4096,), jnp.float32).astype(jnp.bfloat16)
    step_size = jnp.array(-1e-3, jnp.float32)
    key = jax.random.PRNGKey(3)
    d = optimizers._stochastic_round_update(u, p, step_size, key)
    target = p.astype(jnp.float32) + step_size * u.astype(jnp.float32)
    expected = train_state_nnx.stochastic_round_to(target, jnp.bfloat16, key)
    np.testing.assert_array_equal(np.asarray((p + d).astype(jnp.float32)), np.asarray(expected.astype(jnp.float32)))

  def test_stochastic_round_update_never_overflows_to_inf(self):
    # pylint: disable=protected-access
    # At the largest finite bf16, a sub-ULP step that stochastically rounds up would overflow to inf; the shared
    # helper falls back to round-to-nearest, so the weight stays finite.
    p = jnp.full((4096,), jnp.finfo(jnp.bfloat16).max, jnp.bfloat16)
    u = jnp.ones((4096,), jnp.bfloat16)
    d = optimizers._stochastic_round_update(u, p, jnp.array(1e35, jnp.float32), jax.random.PRNGKey(0))
    self.assertTrue(bool(jnp.all(jnp.isfinite(p + d))))

  def test_stochastic_rounding_pytree_leaf_and_step_key_folding(self):
    # Covers adam_pax_low_memory update_fn's update_rounding == 'stochastic' branch:
    # verifies that base_key folds in both step count and per-leaf
    # enumeration index i across a multi-leaf PyTree with mixed bf16 and fp32 leaves.
    params = {
        "leaf_a": jnp.ones((128,), dtype=jnp.bfloat16),
        "leaf_b": jnp.ones((128,), dtype=jnp.bfloat16),
        "leaf_f32": jnp.ones((16,), dtype=jnp.float32),
    }
    # Identical gradients on leaf_a and leaf_b produce identical RMS-normalized mu,
    # so any difference between their updates comes solely from fold_in(base_key, i).
    grads = {
        "leaf_a": -jnp.ones((128,), dtype=jnp.bfloat16),
        "leaf_b": -jnp.ones((128,), dtype=jnp.bfloat16),
        "leaf_f32": -jnp.ones((16,), dtype=jnp.float32),
    }

    opt_seed0 = optimizers.adam_pax_low_memory(
        learning_rate_fn=1e-3,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding="stochastic",
        stochastic_rounding_seed=0,
    )
    opt_seed0_dup = optimizers.adam_pax_low_memory(
        learning_rate_fn=1e-3,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding="stochastic",
        stochastic_rounding_seed=0,
    )
    opt_seed1 = optimizers.adam_pax_low_memory(
        learning_rate_fn=1e-3,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding="stochastic",
        stochastic_rounding_seed=1,
    )

    state0 = opt_seed0.init(params)
    updates_step1, state1 = opt_seed0.update(grads, state0, params)
    updates_step2, _ = opt_seed0.update(grads, state1, params)

    # 1. Distinct leaf indices (i=0 vs i=1) receive distinct folded keys on the same step.
    self.assertFalse(jnp.array_equal(updates_step1["leaf_a"], updates_step1["leaf_b"]))
    # 2. Distinct step counts (count=0 vs count=1) fold distinct base_keys for the same leaf.
    self.assertFalse(jnp.array_equal(updates_step1["leaf_a"], updates_step2["leaf_a"]))
    # 3. The float32 leaf in the same PyTree takes the non-bf16 passthrough branch on every step.
    self.assertTrue(jnp.allclose(updates_step1["leaf_f32"], jnp.full((16,), 1e-3, dtype=jnp.float32), atol=1e-6))
    self.assertTrue(jnp.array_equal(updates_step1["leaf_f32"], updates_step2["leaf_f32"]))

    # 4. Same stochastic_rounding_seed reproduces identical PyTree updates; a different seed diverges.
    updates_dup, _ = opt_seed0_dup.update(grads, opt_seed0_dup.init(params), params)
    updates_seed1, _ = opt_seed1.update(grads, opt_seed1.init(params), params)
    for k in params:
      self.assertTrue(jnp.array_equal(updates_step1[k], updates_dup[k]))
    self.assertFalse(jnp.array_equal(updates_step1["leaf_a"], updates_seed1["leaf_a"]))

    # 5. End-to-end config wiring for bf16_update_rounding=stochastic via get_optimizer.
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "bf16_update_rounding=stochastic",
        "scan_layers=False",
    ]
    config = pyconfig.initialize(argv)
    lr_schedule = maxtext_utils.create_learning_rate_schedule(config)
    opt_from_config = optimizers.get_optimizer(config, lr_schedule)
    cfg_state = opt_from_config.init(params)
    cfg_updates, cfg_state = opt_from_config.update(grads, cfg_state, params)
    self.assertEqual(cfg_updates["leaf_a"].dtype, jnp.bfloat16)
    self.assertEqual(int(cfg_state.count), 1)

  def _moe_params_and_grads(self):
    """Builds a toy PyTree with routed MoE, router, shared-expert, and attention params."""
    params = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": jnp.ones((2, 4, 8), jnp.float32),
                "wi_1": jnp.ones((2, 4, 8), jnp.float32),
                "wo": jnp.ones((2, 8, 4), jnp.float32),
                "gate": {"kernel": jnp.ones((4, 2), jnp.float32)},
            },
            "shared_experts": {"wo": {"kernel": jnp.ones((8, 4), jnp.float32)}},
        },
        "attention": {"out": {"kernel": jnp.ones((4, 4), jnp.float32)}},
    }
    grads = jax.tree_util.tree_map(lambda p: -jnp.ones_like(p), params)
    return params, grads

  def test_is_routed_moe_expert_path(self):
    # pylint: disable=protected-access
    params, _ = self._moe_params_and_grads()
    flagged = {
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_flatten_with_path(params)[0]
        if optimizers._is_routed_moe_expert_path(path)
    }
    self.assertEqual(
        flagged,
        {
            "['moe_block']['MoeBlock_0']['wi_0']",
            "['moe_block']['MoeBlock_0']['wi_1']",
            "['moe_block']['MoeBlock_0']['wo']",
        },
    )

  @parameterized.parameters("nearest", "kahan", "stochastic")
  def test_moe_expert_lr_multiplier_scales_only_routed_experts(self, rounding):
    params, grads = self._moe_params_and_grads()

    def _updates(multiplier):
      opt = optimizers.adam_pax_low_memory(
          learning_rate_fn=0.1,
          beta1=0.0,
          epsilon=1e-8,
          epsilon_root=0.0,
          weight_decay=0.0,
          update_rounding=rounding,
          moe_expert_lr_multiplier=multiplier,
      )
      updates, _ = opt.update(grads, opt.init(params), params)
      return updates

    base = _updates(1.0)
    scaled = _updates(3.0)
    moe = scaled["moe_block"]["MoeBlock_0"]
    base_moe = base["moe_block"]["MoeBlock_0"]
    for name in ("wi_0", "wi_1", "wo"):
      self.assertTrue(jnp.allclose(moe[name], 3.0 * base_moe[name], rtol=1e-6), name)
      self.assertTrue(jnp.allclose(moe[name], 0.3, rtol=1e-6), name)
    # Router, shared experts, and non-MoE params keep the base learning rate.
    self.assertTrue(jnp.array_equal(moe["gate"]["kernel"], base_moe["gate"]["kernel"]))
    self.assertTrue(
        jnp.array_equal(
            scaled["moe_block"]["shared_experts"]["wo"]["kernel"], base["moe_block"]["shared_experts"]["wo"]["kernel"]
        )
    )
    self.assertTrue(jnp.array_equal(scaled["attention"]["out"]["kernel"], base["attention"]["out"]["kernel"]))

  def test_moe_expert_lr_multiplier_default_matches_omitted(self):
    params, grads = self._moe_params_and_grads()
    opt_default = self._make_opt("kahan", lr=0.1)
    opt_explicit = optimizers.adam_pax_low_memory(
        learning_rate_fn=lambda step: 0.1,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding="kahan",
        stochastic_rounding_seed=0,
        moe_expert_lr_multiplier=1.0,
    )
    updates_default, _ = opt_default.update(grads, opt_default.init(params), params)
    updates_explicit, _ = opt_explicit.update(grads, opt_explicit.init(params), params)
    for a, b in zip(jax.tree_util.tree_leaves(updates_default), jax.tree_util.tree_leaves(updates_explicit)):
      self.assertTrue(jnp.array_equal(a, b))

  def test_moe_expert_lr_multiplier_config(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax", "moe_expert_lr_multiplier=2.0"]
    with self.assertRaisesRegex(ValueError, "requires opt_type='adam_pax_low_memory'"):
      pyconfig.initialize(argv)

    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "moe_expert_lr_multiplier=6.0",
        "scan_layers=False",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)
      _, kwargs = mock_opt.call_args
      self.assertEqual(kwargs["moe_expert_lr_multiplier"], 6.0)

  @parameterized.parameters((0.0,), (0.25,))
  def test_rms_normalization_values(self, epsilon_root):
    # Rows with distinct magnitudes: each row is divided by its own RMS over the last axis.
    params = {"w": jnp.zeros((3, 2), jnp.float32)}
    grads = {"w": jnp.array([[3.0, 4.0], [30.0, 40.0], [0.0, 0.0]], jnp.float32)}
    opt = self._make_opt(lr=1.0, epsilon=1e-6, epsilon_root=epsilon_root)
    updates, _ = opt.update(grads, opt.init(params), params)
    g = np.array(grads["w"])
    rms = np.sqrt(np.mean(g**2, axis=-1, keepdims=True) + epsilon_root) + 1e-6
    np.testing.assert_allclose(np.array(updates["w"]), -g / rms, rtol=1e-5, atol=1e-7)

  def test_rms_reduction_axis_skips_scan_axes(self):
    # pylint: disable=protected-access
    self.assertIsNone(optimizers._rms_reduction_axis(0, ()))
    self.assertEqual(optimizers._rms_reduction_axis(2, ()), 1)
    # A scanned 1-D param `(features, layers)` reduces over features, one scale per layer.
    self.assertEqual(optimizers._rms_reduction_axis(2, (1,)), 0)
    # A scanned kernel `[in, layers, out]` still reduces over `out`.
    self.assertEqual(optimizers._rms_reduction_axis(3, (1,)), 2)
    # A stack of scalars normalizes each element by its own magnitude.
    self.assertEqual(optimizers._rms_reduction_axis(1, (0,)), ())

  def test_scanned_params_match_unscanned_layers(self):
    # A scanned stack of 1-D params gets the same per-layer normalization as the unscanned layers.
    layer_grads = [jnp.array([1.0, 2.0, 3.0]), jnp.array([10.0, -20.0, 5.0])]
    unscanned_params = {"layers_0": {"scale": jnp.zeros(3)}, "layers_1": {"scale": jnp.zeros(3)}}
    unscanned_grads = {"layers_0": {"scale": layer_grads[0]}, "layers_1": {"scale": layer_grads[1]}}
    unscanned = self._make_opt(lr=1.0)
    unscanned_updates, _ = unscanned.update(unscanned_grads, unscanned.init(unscanned_params), unscanned_params)

    scanned_params = {"layers": {"scale": jnp.zeros((3, 2))}}  # (features, layers), param_scan_axis=1
    scanned_grads = {"layers": {"scale": jnp.stack(layer_grads, axis=1)}}
    scanned = optimizers.adam_pax_low_memory(
        learning_rate_fn=1.0,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        param_scan_axes={("layers", "scale"): (1,)},
    )
    scanned_updates, _ = scanned.update(scanned_grads, scanned.init(scanned_params), scanned_params)
    for i in range(2):
      np.testing.assert_allclose(
          np.array(scanned_updates["layers"]["scale"][:, i]),
          np.array(unscanned_updates[f"layers_{i}"]["scale"]),
          rtol=1e-6,
      )

  def test_get_param_scan_axes_from_nnx_model(self):
    class Toy(nnx.Module):

      def __init__(self):
        scan_metadata = {nnx.PARTITION_NAME: "layers", "param_scan_axis": 1, "sharding_names": ("embed", "layers")}
        self.scanned = nnx.Param(jnp.ones((4, 3)), **scan_metadata)
        self.plain = nnx.Param(jnp.ones((4,)))

    self.assertEqual(optimizers.get_param_scan_axes(Toy()), {("scanned",): (1,)})

  def test_get_optimizer_requires_model_with_scan_layers(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "scan_layers=True"]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with self.assertRaisesRegex(ValueError, "scan_layers=True needs the NNX `model`"):
      optimizers.get_optimizer(config, learning_rate_schedule)

  def test_get_optimizer_uses_model_scan_axes(self):
    class Toy(nnx.Module):

      def __init__(self):
        scan_metadata = {nnx.PARTITION_NAME: "layers", "param_scan_axis": 1, "sharding_names": ("embed", "layers")}
        self.scanned = nnx.Param(jnp.ones((4, 3)), **scan_metadata)

    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "scan_layers=True"]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule, model=Toy())
      _, kwargs = mock_opt.call_args
      self.assertEqual(kwargs["param_scan_axes"], {("scanned",): (1,)})

  def test_get_param_scan_axes_infers_pipeline_vmap_axes(self):
    # Mirrors how pipeline parallelism builds its weights: `NNXScannedPipelineStage` vmaps the layers of a stage
    # onto `param_scan_axis` and `create_nnx_pipeline` vmaps the stages onto axis 0. `nnx.vmap` records each axis
    # only through its partition name in the logical axis names, with no `param_scan_axis`.
    class Layer(nnx.Module):

      def __init__(self, rngs):
        del rngs
        self.kernel = nnx.Param(jnp.ones((4, 8)), out_sharding=("embed", "mlp"))
        self.scale = nnx.Param(jnp.ones((8,)), out_sharding=("norm",))

    def stage_fn(rngs):
      return nnx.vmap(
          Layer,
          in_axes=0,
          out_axes=nnx.StateAxes({nnx.Param: 1, ...: 0}),
          axis_name="layers_per_stage",
          transform_metadata={nnx.PARTITION_NAME: "layers_per_stage"},
      )(rngs.fork(split=3))

    def split_stage(rngs):
      return nnx.split(stage_fn(rngs), nnx.Param, ...)

    graphdef, params, rest = nnx.vmap(
        split_stage, in_axes=0, out_axes=(None, 0, 0), transform_metadata={nnx.PARTITION_NAME: "layers"}
    )(nnx.Rngs(0).fork(split=2))
    pipeline = nnx.merge(graphdef, params, rest)
    self.assertEqual(pipeline.kernel.shape, (2, 4, 3, 8))  # [stages, embed, layers_per_stage, mlp]
    self.assertEqual(pipeline.scale.shape, (2, 8, 3))  # [stages, norm, layers_per_stage]
    self.assertEqual(muon_utils.get_scan_axes(pipeline.kernel), ())  # No `param_scan_axis` metadata.
    self.assertEqual(optimizers.get_param_scan_axes(pipeline), {("kernel",): (0, 2), ("scale",): (0, 2)})

  def test_logical_stack_axes_from_partition_name_only(self):
    # pylint: disable=protected-access
    stacked = nnx.Param(
        jnp.ones((3, 8)), **{nnx.PARTITION_NAME: "layers_per_stage", "out_sharding": ("layers_per_stage", "embed")}
    )
    self.assertEqual(optimizers._logical_stack_axes(stacked), (0,))
    # The partition name itself marks the stacked axis, whatever it is called.
    renamed = nnx.Param(
        jnp.ones((8, 3)), **{nnx.PARTITION_NAME: "stage_layers", "out_sharding": ("embed", "stage_layers")}
    )
    self.assertEqual(optimizers._logical_stack_axes(renamed), (1,))
    # Feature axes only, or logical names that don't line up with the array's axes, give no stacked axes.
    self.assertEqual(optimizers._logical_stack_axes(nnx.Param(jnp.ones((4, 8)), out_sharding=("embed", "mlp"))), ())
    self.assertEqual(optimizers._logical_stack_axes(nnx.Param(jnp.ones((4, 8)), out_sharding=("layers",))), ())
    self.assertEqual(optimizers._logical_stack_axes(nnx.Param(jnp.ones((4, 8)))), ())

  def test_logical_stack_axes_ignores_none_partition_name(self):
    # pylint: disable=protected-access
    unsharded = nnx.Param(jnp.ones((4, 8)), **{nnx.PARTITION_NAME: None, "out_sharding": (None, "embed")})
    self.assertEqual(optimizers._logical_stack_axes(unsharded), ())

  def test_get_optimizer_warns_without_scan_axes_under_pipeline_parallelism(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "scan_layers=True"]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)

    class PipelineConfig:
      using_pipeline_parallelism = True

      def __getattr__(self, name):
        return getattr(config, name)

    class Toy(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((4, 8)))

    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      optimizers.get_optimizer(PipelineConfig(), learning_rate_schedule, model=Toy())
      messages = [call.args[0] for call in mock_warning.call_args_list]
      self.assertTrue(any("found no layer-scan axes" in m for m in messages), messages)

  def _low_memory_config(self):
    """Returns a config for an unmocked bfloat16 `adam_pax_low_memory` run (no warmup, so step 0 updates)."""
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "scan_layers=False",
        "weight_dtype=bfloat16",
        "learning_rate=1e-2",
        "warmup_steps_fraction=0.0",
    ]
    return pyconfig.initialize(argv)

  def test_nnx_optimizer_update_under_jit(self):
    # Unmocked get_optimizer -> nnx.Optimizer.update under jit, with float32 gradients for bfloat16 params.
    config = self._low_memory_config()
    model = _LowMemoryToy()
    tx = optimizers.get_optimizer(config, maxtext_utils.create_learning_rate_schedule(config), model=model)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    grads = jax.tree.map(lambda x: jnp.ones(x.shape, jnp.float32), nnx.state(model, nnx.Param))

    @nnx.jit
    def train_step(model, optimizer, grads):
      optimizer.update(model, grads)

    for _ in range(2):
      train_step(model, optimizer, grads)
    self.assertEqual(int(optimizer.step[...]), 2)
    self.assertEqual(model.kernel[...].dtype, jnp.bfloat16)
    self.assertEqual(model.scale[...].dtype, jnp.bfloat16)
    self.assertTrue(bool(jnp.all(model.kernel[...] < 1.0)))  # Positive gradients move the weights down.
    nu_leaves = [x for p, x in _opt_state_leaves(optimizer) if "nu" in p]
    self.assertEqual([x.shape for x in nu_leaves], [()])  # The 0-d placeholder, not a second moment.

  def test_checkpoint_round_trip_keeps_0d_nu_placeholder(self):
    config = self._low_memory_config()
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)

    def make_state():
      model = _LowMemoryToy()
      tx = optimizers.get_optimizer(config, learning_rate_schedule, model=model)
      return train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, tx, wrt=nnx.Param))

    state = make_state()
    state.apply_gradients(jax.tree.map(lambda x: jnp.ones(x.shape, jnp.float32), nnx.state(state.model, nnx.Param)))
    saved = nnx.state(state).to_pure_dict()
    manager = checkpointing.create_orbax_checkpoint_manager(
        os.path.join(self.create_tempdir().full_path, "ckpt"),
        enable_checkpointing=True,
        use_async=False,
        save_interval_steps=1,
        dataset_type="tfds",
    )
    checkpointing.maybe_save_checkpoint(manager, nnx.state(state), _checkpoint_config(), data_iterator=None, step=1)
    checkpointing.wait_until_finished(manager)

    sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(jax.devices(), ("x",)), jax.sharding.PartitionSpec())
    abstract = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding) if hasattr(x, "shape") else x,
        nnx.eval_shape(lambda: nnx.state(make_state())),
    )
    restored, _ = checkpointing.load_state_if_possible(
        manager,
        data_iterator=None,
        load_parameters_from_path="",
        load_full_state_from_path="",
        checkpoint_storage_concurrent_gb=8,
        abstract_unboxed_pre_state=abstract,
        dataset_type="tfds",
        maxtext_config=_checkpoint_config(),
    )
    restored = restored["items"].to_pure_dict()

    self.assertEqual(jax.tree_util.tree_structure(saved), jax.tree_util.tree_structure(restored))
    for (path, want), have in zip(jax.tree_util.tree_leaves_with_path(saved), jax.tree_util.tree_leaves(restored)):
      with self.subTest(path=jax.tree_util.keystr(path)):
        self.assertEqual((have.shape, have.dtype), (want.shape, want.dtype))
        np.testing.assert_array_equal(np.asarray(have, np.float32), np.asarray(want, np.float32))
    nu_shapes = [x.shape for p, x in jax.tree_util.tree_leaves_with_path(restored) if "nu" in jax.tree_util.keystr(p)]
    self.assertEqual(nu_shapes, [()])

  def test_warns_when_no_scan_axes_match(self):
    params = {"w": jnp.ones((2, 4), jnp.float32)}
    opt = optimizers.adam_pax_low_memory(
        learning_rate_fn=0.1,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        param_scan_axes={("decoder", "layers", "kernel"): (1,)},
    )
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      opt.update(params, opt.init(params), params)
      mock_warning.assert_called_once()
      self.assertIn("no layer-scan axes were applied", mock_warning.call_args[0][0])

  def test_get_optimizer_forwards_mu_dtype(self):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "scan_layers=False",
        "weight_dtype=bfloat16",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)
      _, kwargs = mock_opt.call_args
      # mu_dtype defaults to weight_dtype, which keeps each param's own dtype.
      self.assertIsNone(kwargs["mu_dtype"])
      self.assertIsNone(kwargs["param_scan_axes"])

    config = pyconfig.initialize(argv + ["mu_dtype=float32"])
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)
      _, kwargs = mock_opt.call_args
      self.assertEqual(jnp.dtype(kwargs["mu_dtype"]), jnp.float32)

  def test_get_optimizer_forwards_rounding_and_seed(self):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "bf16_update_rounding=stochastic",
        "stochastic_rounding_seed=7",
        "scan_layers=False",
        "weight_dtype=bfloat16",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)
      _, kwargs = mock_opt.call_args
      self.assertEqual(kwargs["update_rounding"], "stochastic")
      self.assertEqual(kwargs["stochastic_rounding_seed"], 7)

  def test_get_optimizer_warns_rounding_without_bf16_weights(self):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "bf16_update_rounding=kahan",
        "scan_layers=False",
        "weight_dtype=float32",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      optimizers.get_optimizer(config, learning_rate_schedule)
      messages = [call.args[0] for call in mock_warning.call_args_list]
      self.assertTrue(any("only affects bfloat16 parameters" in m for m in messages), messages)

  @parameterized.parameters("kahan", "stochastic")
  def test_rounding_conflicts_with_param_update_stochastic_rounding(self, rounding):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        f"bf16_update_rounding={rounding}",
        "param_update_stochastic_rounding=True",
    ]
    with self.assertRaisesRegex(ValueError, "param_update_stochastic_rounding=True cannot be combined"):
      pyconfig.initialize(argv)

  def test_nearest_rounding_allows_param_update_stochastic_rounding(self):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "param_update_stochastic_rounding=True",
    ]
    config = pyconfig.initialize(argv)
    self.assertTrue(config.param_update_stochastic_rounding)
    self.assertEqual(config.bf16_update_rounding, "nearest")

  @parameterized.named_parameters(
      ("wrong_opt_type", {"opt_type": "adam_pax", "bf16_update_rounding": "kahan"}, "requires opt_type="),
      (
          "double_rounding",
          {
              "opt_type": "adam_pax_low_memory",
              "bf16_update_rounding": "stochastic",
              "param_update_stochastic_rounding": True,
          },
          "param_update_stochastic_rounding=True cannot be combined",
      ),
  )
  def test_rl_config_rejects_invalid_rounding(self, overrides, error):
    # RL training builds an RLConfig, which does not inherit MaxTextConfig's validator.
    with self.assertRaisesRegex(ValueError, error):
      pyconfig.types.RLConfig(run_name="test", model_name="qwen3-4b", **overrides)

  def test_rl_config_rejects_moe_expert_lr_multiplier_without_low_memory_opt_type(self):
    # RL training builds an RLConfig, which does not inherit MaxTextConfig's validator.
    with self.assertRaisesRegex(ValueError, "moe_expert_lr_multiplier=2.0 requires opt_type="):
      pyconfig.types.RLConfig(run_name="test", model_name="qwen3-4b", opt_type="adam_pax", moe_expert_lr_multiplier=2.0)
    config = pyconfig.types.RLConfig(
        run_name="test", model_name="qwen3-4b", opt_type="adam_pax_low_memory", moe_expert_lr_multiplier=2.0
    )
    self.assertEqual(config.moe_expert_lr_multiplier, 2.0)

  def test_rl_config_accepts_valid_rounding(self):
    config = pyconfig.types.RLConfig(
        run_name="test", model_name="qwen3-4b", opt_type="adam_pax_low_memory", bf16_update_rounding="kahan"
    )
    self.assertEqual(config.bf16_update_rounding, "kahan")
    config = pyconfig.types.RLConfig(run_name="test", model_name="qwen3-4b", param_update_stochastic_rounding=True)
    self.assertEqual(config.bf16_update_rounding, "nearest")

  def test_mu_dtype_overrides_param_dtype(self):
    params = {"w": jnp.ones((2, 4), jnp.bfloat16)}
    opt = optimizers.adam_pax_low_memory(
        learning_rate_fn=1e-3, beta1=0.9, epsilon=1e-8, epsilon_root=0.0, weight_decay=0.0, mu_dtype=jnp.float32
    )
    _, state = opt.update(params, opt.init(params), params)
    self.assertEqual(state.mu["w"].dtype, jnp.float32)

  def test_moe_expert_lr_multiplier_must_be_positive(self):
    argv = ["", get_test_config_path(), "run_name=test", "opt_type=adam_pax_low_memory", "moe_expert_lr_multiplier=0"]
    with self.assertRaisesRegex(ValueError, "moe_expert_lr_multiplier"):
      pyconfig.initialize(argv)

  def test_is_routed_moe_expert_path_names_and_fallbacks(self):
    # pylint: disable=protected-access
    is_expert = optimizers._is_routed_moe_expert_path

    def dict_path(*names):
      return tuple(jax.tree_util.DictKey(n) for n in names)

    # `.name` (attribute) and `.idx` (sequence) path entries are recognized alongside dict keys.
    self.assertTrue(
        is_expert((jax.tree_util.GetAttrKey("MoeBlock_0"), jax.tree_util.SequenceKey(0), jax.tree_util.DictKey("wo")))
    )
    # Fused `wi` and other MoE block names (Qwen3-Next `routed_experts`).
    self.assertTrue(is_expert(dict_path("MoeBlock_0", "wi")))
    self.assertTrue(is_expert(dict_path("moe_block", "routed_experts", "wo")))
    # Shared experts, routers, and dense MLPs keep the base learning rate.
    self.assertFalse(is_expert(dict_path("moe_block", "shared_expert", "wo")))
    self.assertFalse(is_expert(dict_path("MoeBlock_0", "gate", "kernel")))
    self.assertFalse(is_expert(dict_path("mlp", "wo")))

  def test_moe_expert_lr_multiplier_warns_when_nothing_matches(self):
    params = {"attention": {"out": {"kernel": jnp.ones((4, 4), jnp.float32)}}}
    opt = optimizers.adam_pax_low_memory(
        learning_rate_fn=0.1, beta1=0.0, epsilon=1e-8, epsilon_root=0.0, weight_decay=0.0, moe_expert_lr_multiplier=2.0
    )
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      opt.update(params, opt.init(params), params)
      mock_warning.assert_called_once()
      self.assertIn("matched no routed MoE expert weights", mock_warning.call_args[0][0])

  @parameterized.parameters("kahan", "stochastic")
  def test_moe_expert_lr_multiplier_bf16_sub_ulp(self, rounding):
    # bf16 params with a sub-ULP base LR exercise the per-leaf step size inside the bf16 rounding branches.
    params, grads = self._moe_params_and_grads()
    params = jax.tree_util.tree_map(lambda p: p.astype(jnp.bfloat16), params)
    grads = jax.tree_util.tree_map(lambda g: g.astype(jnp.bfloat16), grads)
    opt = optimizers.adam_pax_low_memory(
        learning_rate_fn=1e-3,
        beta1=0.0,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding=rounding,
        moe_expert_lr_multiplier=3.0,
    )
    out, _ = self._run(opt, params, grads, steps=50)
    expert = float(jnp.mean(out["moe_block"]["MoeBlock_0"]["wo"].astype(jnp.float32)))
    attention = float(jnp.mean(out["attention"]["out"]["kernel"].astype(jnp.float32)))
    self.assertAlmostEqual(expert, 1.0 + 50 * 3e-3, delta=8e-3)
    self.assertAlmostEqual(attention, 1.0 + 50 * 1e-3, delta=8e-3)

  @parameterized.product(rounding=("kahan", "stochastic"), start=(1.0, -1.0), direction=(1.0, -1.0))
  def test_rounding_sign_and_direction(self, rounding, start, direction):
    # Negative weights and downward steps (crossing the exponent boundary at |p| = 1, where the ULP halves).
    params = {"w": jnp.full((32, 32), start, jnp.bfloat16)}
    grads = {"w": jnp.full((32, 32), -direction, jnp.bfloat16)}
    steps = 20
    out, state = self._run(self._make_opt(rounding), params, grads, steps)
    reached = out["w"].astype(jnp.float32)
    if rounding == "kahan":
      reached += state.nu["w"].astype(jnp.float32)  # The weight plus the residual it is still owed.
    self.assertAlmostEqual(float(jnp.mean(reached)), start + direction * steps * 1e-3, delta=2e-3)

  def test_kahan_residual_tracks_weight_actually_reached(self):
    # p = 2^-18 and a step of ~130.1 * 2^-17: the old and new weights differ by far more than 2x, so the
    # bf16 delta cannot represent the exact step. p + r must still equal the exact target.
    p0 = 2.0**-18
    lr = 130.6 * 2.0**-17 - p0
    params = {"w": jnp.array([p0], jnp.bfloat16)}
    grads = {"w": jnp.array([-1.0], jnp.bfloat16)}
    out, state = self._run(self._make_opt("kahan", lr=lr), params, grads, steps=1)
    reached = float(out["w"][0]) + float(state.nu["w"][0])
    self.assertAlmostEqual(reached, p0 + lr, delta=0.01 * 2.0**-17)

  def test_kahan_zero_update_guard_with_nonzero_residual(self):
    # Build up a non-zero residual with sub-ULP steps.
    params = {"w": jnp.ones((1, 4), jnp.bfloat16)}
    opt = self._make_opt("kahan")
    params, state = self._run(opt, params, {"w": -jnp.ones((1, 4), jnp.bfloat16)}, steps=3)
    self.assertTrue(jnp.all(state.nu["w"] != 0))
    residual = state.nu["w"]
    # Entry 0 is newly masked (zero weight, zero update); entry 1 is active with a momentarily zero update.
    params = {"w": params["w"].at[0, 0].set(0.0)}
    grads = {"w": jnp.array([[0.0, 0.0, -1.0, -1.0]], jnp.bfloat16)}
    updates, new_state = opt.update(grads, state, params)
    out = optax.apply_updates(params, updates)
    self.assertEqual(float(out["w"][0, 0]), 0.0)
    self.assertEqual(float(new_state.nu["w"][0, 0]), 0.0)
    # The active weight keeps carrying its residual (nothing is applied while it is sub-ULP).
    self.assertEqual(float(out["w"][0, 1]), float(params["w"][0, 1]))
    self.assertEqual(float(new_state.nu["w"][0, 1]), float(residual[0, 1]))

  def test_momentum_ema_runs_in_float32(self):
    # beta1 = 0.99: the step-1 bias-corrected decay 0.4975 would round to 0.498 in bf16 (~22% error in mu).
    params = {"w": jnp.zeros((1, 2), jnp.bfloat16)}
    opt = self._make_opt(lr=1e-3, beta1=0.99)
    state = opt.init(params)
    _, state = opt.update({"w": jnp.ones((1, 2), jnp.bfloat16)}, state, params)
    _, state = opt.update({"w": -jnp.ones((1, 2), jnp.bfloat16)}, state, params)
    decay = 0.99 * (1.0 - 0.99) / (1.0 - 0.99**2)
    self.assertAlmostEqual(float(state.mu["w"][0, 0]), 2.0 * decay - 1.0, delta=1e-4)

  @parameterized.parameters("nearest", "kahan", "stochastic")
  def test_bf16_momentum_and_weight_decay(self, rounding):
    # Multi-step bf16 run with momentum and weight decay, against a float32-param reference.
    params = {"w": jnp.full((16, 16), 2.0, jnp.bfloat16)}
    grads = {"w": -jnp.ones((16, 16), jnp.bfloat16)}
    kwargs = {"lr": 1e-3, "beta1": 0.9, "weight_decay": 0.1}
    reference, _ = self._run(self._make_opt(**kwargs), {"w": params["w"].astype(jnp.float32)}, grads, 30)
    out, state = self._run(self._make_opt(rounding, **kwargs), params, grads, 30)
    mean_ref = float(jnp.mean(reference["w"]))
    mean_out = float(jnp.mean(out["w"].astype(jnp.float32)))
    if rounding == "kahan":
      mean_out += float(jnp.mean(state.nu["w"].astype(jnp.float32)))  # Include the residual still owed.
    self.assertNotAlmostEqual(mean_ref, 2.0, delta=1e-2)  # The reference moved by several bf16 ULPs.
    if rounding == "nearest":
      # Each step (~8e-4) is below half a bf16 ULP at 2.0 (7.8e-3), so round-to-nearest stays put.
      self.assertEqual(mean_out, 2.0)
    else:
      self.assertAlmostEqual(mean_out, mean_ref, delta=4e-3)

  def test_skip_step_on_spikes_with_bf16_updates(self):
    # bf16 params give bf16 updates while gradients are float32; both lax.cond branches must agree on dtype.
    params = {"w": jnp.ones((2, 4), jnp.bfloat16)}
    grads = {"w": jnp.ones((2, 4), jnp.float32)}
    opt = optimizers.skip_step_on_spikes(self._make_opt("kahan"), interval=4, scaling_factor=3.0)
    state = opt.init(params)
    for loss in (1.0, 1.0, 1.0, 100.0):  # The last step is a spike and is skipped.
      updates, state = jax.jit(opt.update)(grads, state, params, loss=jnp.array(loss), grad_norm=jnp.array(1.0))
      self.assertEqual(updates["w"].dtype, jnp.bfloat16)
    self.assertTrue(bool(state["is_skipped"]))
    self.assertTrue(jnp.all(updates["w"] == 0))

  def _idle_aware_opt(
      self,
      rounding="nearest",
      enabled=True,
      beta1=0.9,
      lr=0.1,
      weight_decay=0.0,
      moe_expert_lr_multiplier=1.0,
      mask=None,
  ):
    """Builds an `adam_pax_low_memory` optimizer for idle-aware MoE unit tests."""
    return optimizers.adam_pax_low_memory(
        learning_rate_fn=lr,
        beta1=beta1,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=weight_decay,
        mask=mask,
        update_rounding=rounding,
        moe_expert_lr_multiplier=moe_expert_lr_multiplier,
        moe_expert_idle_aware_update=enabled,
    )

  def test_idle_aware_blends_row_and_tensor_rms_every_step(self):
    params, grads1 = self._moe_params_and_grads()
    opt = self._idle_aware_opt(beta1=0.0)
    _, state1 = opt.update(grads1, opt.init(params), params)
    grads2 = jax.tree_util.tree_map(lambda g: g * 2.0, grads1)
    grads2["moe_block"]["MoeBlock_0"]["wi_0"] = grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(7.0)
    default_opt = self._idle_aware_opt(beta1=0.0, enabled=False)
    _, default_state1 = default_opt.update(grads1, default_opt.init(params), params)
    default_updates2, _ = default_opt.update(grads2, default_state1, params)

    updates2, _ = opt.update(grads2, state1, params)

    g = grads2["moe_block"]["MoeBlock_0"]["wi_0"].astype(jnp.float32)
    row_sq = jnp.mean(jnp.square(g), axis=-1, keepdims=True)
    rms = jnp.sqrt(0.7 * row_sq + 0.3 * jnp.mean(row_sq)) + 1e-8
    expected = (-0.1 * (g / rms).astype(g.dtype)).astype(g.dtype)
    with self.subTest(name="routed_expert_blended_rms"):
      np.testing.assert_allclose(updates2["moe_block"]["MoeBlock_0"]["wi_0"], expected, rtol=1e-6)
    with self.subTest(name="attention_keeps_default_rms"):
      np.testing.assert_array_equal(
          updates2["attention"]["out"]["kernel"], default_updates2["attention"]["out"]["kernel"]
      )
    with self.subTest(name="shared_expert_keeps_default_rms"):
      np.testing.assert_array_equal(
          updates2["moe_block"]["shared_experts"]["wo"]["kernel"],
          default_updates2["moe_block"]["shared_experts"]["wo"]["kernel"],
      )

  @parameterized.named_parameters(("nearest", "nearest"), ("kahan", "kahan"), ("stochastic", "stochastic"))
  def test_idle_aware_idle_expert_keeps_momentum_and_gets_zero_update(self, rounding):
    params, grads = self._moe_params_and_grads()
    opt = self._idle_aware_opt(rounding)
    _, state1 = opt.update(grads, opt.init(params), params)
    mu_before = state1.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    # Step 2: expert 1 receives no tokens (all-zero gradient); expert 0 has one zero gradient entry.
    grads2 = jax.tree_util.tree_map(lambda x: x, grads)
    grads2["moe_block"]["MoeBlock_0"]["wi_0"] = (
        grads["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0).at[0, 0, 0].set(0.0)
    )

    updates, state2 = opt.update(grads2, state1, params)

    mu_after = state2.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd = updates["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="idle_expert_zero_update"):
      np.testing.assert_array_equal(upd[1], jnp.zeros_like(upd[1]))
    with self.subTest(name="idle_expert_preserves_momentum"):
      np.testing.assert_array_equal(mu_after[1], mu_before[1])
    with self.subTest(name="zero_grad_entry_zeroed"):
      self.assertEqual(float(mu_after[0, 0, 0]), 0.0)
      self.assertEqual(float(upd[0, 0, 0]), 0.0)
    with self.subTest(name="active_rows_updated"):
      self.assertTrue(bool(jnp.all(upd[0, 1:] != 0.0)))

  def test_idle_aware_kahan_f32_uses_scalar_nu_placeholder(self):
    params, grads = self._moe_params_and_grads()
    opt = self._idle_aware_opt("kahan")

    _, state = opt.update(grads, opt.init(params), params)

    nu_leaf = state.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="shape"):
      self.assertEqual(nu_leaf.shape, ())
    with self.subTest(name="value"):
      self.assertEqual(float(nu_leaf), 0.0)

  @parameterized.named_parameters(
      ("wrong_opt_type", ("opt_type=adam_pax", "scan_layers=False"), "requires opt_type='adam_pax_low_memory'"),
      ("scan_layers", ("opt_type=adam_pax_low_memory", "scan_layers=True"), "requires scan_layers=False"),
      (
          "moe_flat_fsdp_weights",
          ("opt_type=adam_pax_low_memory", "scan_layers=False", "moe_flat_fsdp_weights=True"),
          "requires moe_flat_fsdp_weights=False",
      ),
      (
          "moe_use_fused_gmm3d",
          ("opt_type=adam_pax_low_memory", "scan_layers=False", "moe_use_fused_gmm3d=True"),
          "requires moe_use_fused_gmm3d=False",
      ),
      (
          "ici_pipeline_parallelism",
          ("opt_type=adam_pax_low_memory", "scan_layers=False", "ici_pipeline_parallelism=2"),
          "pipeline parallelism",
      ),
      (
          "dcn_pipeline_parallelism",
          ("opt_type=adam_pax_low_memory", "scan_layers=False", "dcn_pipeline_parallelism=2"),
          "pipeline parallelism",
      ),
  )
  def test_idle_aware_config_rejects_invalid_options(self, overrides, error):
    argv = ["", get_test_config_path(), "run_name=test", "moe_expert_idle_aware_update=true", *overrides]
    with self.assertRaisesRegex(ValueError, error):
      pyconfig.initialize(argv)

  def test_idle_aware_config_forwards_to_optimizer(self):
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=adam_pax_low_memory",
        "moe_expert_idle_aware_update=true",
        "scan_layers=False",
    ]
    config = pyconfig.initialize(argv)
    learning_rate_schedule = maxtext_utils.create_learning_rate_schedule(config)

    with patch.object(optimizers, "adam_pax_low_memory") as mock_opt:
      optimizers.get_optimizer(config, learning_rate_schedule)

    _, kwargs = mock_opt.call_args
    self.assertTrue(kwargs["moe_expert_idle_aware_update"])

  @parameterized.named_parameters(
      (
          "wrong_opt_type",
          {"opt_type": "adam_pax", "scan_layers": False},
          "moe_expert_idle_aware_update requires opt_type=",
      ),
      ("scan_layers", {"opt_type": "adam_pax_low_memory", "scan_layers": True}, "requires scan_layers=False"),
      (
          "moe_flat_fsdp_weights",
          {"opt_type": "adam_pax_low_memory", "scan_layers": False, "moe_flat_fsdp_weights": True},
          "requires moe_flat_fsdp_weights=False",
      ),
      (
          "moe_use_fused_gmm3d",
          {"opt_type": "adam_pax_low_memory", "scan_layers": False, "moe_use_fused_gmm3d": True},
          "requires moe_use_fused_gmm3d=False",
      ),
      (
          "ici_pipeline_parallelism",
          {"opt_type": "adam_pax_low_memory", "scan_layers": False, "ici_pipeline_parallelism": 2},
          "pipeline parallelism",
      ),
      (
          "dcn_pipeline_parallelism",
          {"opt_type": "adam_pax_low_memory", "scan_layers": False, "dcn_pipeline_parallelism": 2},
          "pipeline parallelism",
      ),
  )
  def test_rl_config_rejects_invalid_idle_aware_options(self, overrides, error):
    # RL training builds an RLConfig, which does not inherit MaxTextConfig's validator.
    with self.assertRaisesRegex(ValueError, error):
      pyconfig.types.RLConfig(run_name="test", model_name="qwen3-4b", moe_expert_idle_aware_update=True, **overrides)

  def test_rl_config_accepts_valid_idle_aware_option(self):
    config = pyconfig.types.RLConfig(
        run_name="test",
        model_name="qwen3-4b",
        opt_type="adam_pax_low_memory",
        scan_layers=False,
        moe_expert_idle_aware_update=True,
    )
    self.assertTrue(config.moe_expert_idle_aware_update)

  def test_idle_aware_damping_skips_3d_attention_kernel(self):
    # 0.7*row + 0.3*mean RMS damping applies only to routed MoE 3D experts, not 3D attention kernels.
    params = {
        "moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.float32)}},
        "attention": {"query": {"kernel": jnp.ones((2, 4, 8), jnp.float32)}},
    }
    grad_arr = jnp.ones((2, 4, 8), jnp.float32).at[1].set(10.0)
    grads = {
        "moe_block": {"MoeBlock_0": {"wi_0": grad_arr}},
        "attention": {"query": {"kernel": grad_arr}},
    }
    idle_opt = self._idle_aware_opt(beta1=0.0, enabled=True)
    default_opt = self._idle_aware_opt(beta1=0.0, enabled=False)
    default_updates, _ = default_opt.update(grads, default_opt.init(params), params)

    idle_updates, _ = idle_opt.update(grads, idle_opt.init(params), params)

    row_sq = jnp.mean(jnp.square(grad_arr), axis=-1, keepdims=True)
    rms = jnp.sqrt(0.7 * row_sq + 0.3 * jnp.mean(row_sq)) + 1e-8
    expected_moe = (-0.1 * (grad_arr / rms)).astype(jnp.float32)
    with self.subTest(name="moe_expert_damped"):
      np.testing.assert_allclose(idle_updates["moe_block"]["MoeBlock_0"]["wi_0"], expected_moe, rtol=1e-6)
      self.assertFalse(
          jnp.allclose(
              idle_updates["moe_block"]["MoeBlock_0"]["wi_0"], default_updates["moe_block"]["MoeBlock_0"]["wi_0"]
          )
      )
    with self.subTest(name="attention_3d_untouched"):
      np.testing.assert_array_equal(
          idle_updates["attention"]["query"]["kernel"], default_updates["attention"]["query"]["kernel"]
      )

  def test_idle_aware_kahan_bf16_idle_residual_and_nm_mask(self):
    # (a) Idle routed expert keeps mu, applies 0 weight update, and preserves non-zero Kahan residual nu (m != 0, u == 0).
    # (b) Permanently N:M-masked weights (m == 0, p == 0, u == 0) keep zero Kahan residual nu == 0.
    params = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": jnp.ones((2, 4, 8), jnp.bfloat16).at[0, 0, 0].set(0.0).at[1, 0, 0].set(0.0),
            }
        }
    }
    opt = self._idle_aware_opt(rounding="kahan", lr=1e-3)
    grads1 = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16).at[0, 0, 0].set(0.0).at[1, 0, 0].set(0.0),
            }
        }
    }
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    mu1 = state1.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu1 = state1.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    # Step 2: expert 1 is completely idle (all-zero gradient); expert 0 keeps [0, 0, 0] N:M-masked.
    grads2 = {"moe_block": {"MoeBlock_0": {"wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0)}}}

    updates2, state2 = opt.update(grads2, state1, params1)
    params2 = optax.apply_updates(params1, updates2)

    mu2 = state2.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu2 = state2.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    p1 = params1["moe_block"]["MoeBlock_0"]["wi_0"]
    p2 = params2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="step1_setup_built_nonzero_state"):
      self.assertTrue(bool(jnp.all(mu1[1, 1:] != 0.0)))
      self.assertTrue(bool(jnp.all(nu1[1, 1:] != 0.0)))
    with self.subTest(name="idle_expert_preserves_mu_weight_and_kahan_residual"):
      np.testing.assert_array_equal(mu2[1], mu1[1])
      np.testing.assert_array_equal(upd2[1], jnp.zeros_like(upd2[1]))
      np.testing.assert_array_equal(p2[1], p1[1])
      np.testing.assert_array_equal(nu2[1, 1:], nu1[1, 1:])
      self.assertTrue(bool(jnp.all(nu2[1, 1:] != 0.0)))
    with self.subTest(name="nm_masked_entries_keep_zero_mu_nu_and_weight"):
      self.assertEqual(float(mu2[0, 0, 0]), 0.0)
      self.assertEqual(float(nu2[0, 0, 0]), 0.0)
      self.assertEqual(float(upd2[0, 0, 0]), 0.0)
      self.assertEqual(float(p2[0, 0, 0]), 0.0)
      self.assertEqual(float(mu2[1, 0, 0]), 0.0)
      self.assertEqual(float(nu2[1, 0, 0]), 0.0)

  def test_idle_aware_weight_decay_preserves_idle_expert_and_kahan_residual(self):
    """Positive weight_decay still yields zero update and preserves Kahan residual on idle experts."""
    params = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": jnp.ones((2, 4, 8), jnp.bfloat16),
                "wo": jnp.ones((2, 4, 8), jnp.bfloat16),
            }
        }
    }
    trainable_mask = {"moe_block": {"MoeBlock_0": {"wi_0": True, "wo": False}}}
    opt = optax.masked(self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.1), trainable_mask)
    grads1 = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16),
                "wo": -jnp.ones((2, 4, 8), jnp.bfloat16),
            }
        }
    }
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    grads2 = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0),
                "wo": grads1["moe_block"]["MoeBlock_0"]["wo"],
            }
        }
    }

    updates2, state2 = opt.update(grads2, state1, params1)

    mu1 = state1.inner_state.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu1 = state1.inner_state.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    mu2 = state2.inner_state.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu2 = state2.inner_state.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="frozen_leaf_masked_node"):
      np.testing.assert_array_equal(updates1["moe_block"]["MoeBlock_0"]["wo"], grads1["moe_block"]["MoeBlock_0"]["wo"])
      self.assertIsInstance(state1.inner_state.nu["moe_block"]["MoeBlock_0"]["wo"], optax.MaskedNode)
    with self.subTest(name="idle_expert_skips_weight_decay_and_preserves_state"):
      np.testing.assert_array_equal(upd2[1], jnp.zeros_like(upd2[1]))
      np.testing.assert_array_equal(mu2[1], mu1[1])
      np.testing.assert_array_equal(nu2[1], nu1[1])
      self.assertTrue(bool(jnp.all(nu1[1] != 0.0)))

  def test_idle_aware_bf16_stochastic_with_weight_decay_preserves_idle_expert(self):
    params = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    grads1 = {"moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    opt = self._idle_aware_opt(rounding="stochastic", lr=1e-3, weight_decay=0.1)
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    grads2 = {"moe_block": {"MoeBlock_0": {"wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0)}}}

    updates2, state2 = opt.update(grads2, state1, params1)
    params2 = optax.apply_updates(params1, updates2)

    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="dtype_and_finite"):
      self.assertEqual(upd2.dtype, jnp.bfloat16)
      self.assertTrue(bool(jnp.all(jnp.isfinite(upd2))))
    with self.subTest(name="idle_expert_preserved"):
      np.testing.assert_array_equal(upd2[1], jnp.zeros_like(upd2[1]))
      np.testing.assert_array_equal(
          state2.mu["moe_block"]["MoeBlock_0"]["wi_0"][1], state1.mu["moe_block"]["MoeBlock_0"]["wi_0"][1]
      )
      np.testing.assert_array_equal(
          params2["moe_block"]["MoeBlock_0"]["wi_0"][1], params1["moe_block"]["MoeBlock_0"]["wi_0"][1]
      )

  def test_idle_aware_warns_when_no_3d_routed_experts_match(self):
    params = {
        "attention": {"out": {"kernel": jnp.ones((4, 4), jnp.float32)}},
        "moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 2, 4, 4), jnp.float32)}},
    }
    opt = self._idle_aware_opt(beta1=0.0)

    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      opt.update(params, opt.init(params), params)

    mock_warning.assert_called_once()
    self.assertIn("matched no 3D routed MoE expert weights", mock_warning.call_args[0][0])

  def test_idle_aware_all_experts_idle_no_nan_and_preserves_state(self):
    params = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    grads1 = {"moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    opt = self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.1)
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    zero_grads = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.zeros((2, 4, 8), jnp.bfloat16)}}}

    updates2, state2 = opt.update(zero_grads, state1, params1)

    mu1 = state1.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu1 = state1.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    mu2 = state2.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu2 = state2.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="finite_and_zero_update"):
      self.assertTrue(bool(jnp.all(jnp.isfinite(upd2))))
      np.testing.assert_array_equal(upd2, jnp.zeros_like(upd2))
    with self.subTest(name="mu_and_nu_preserved"):
      np.testing.assert_array_equal(mu2, mu1)
      np.testing.assert_array_equal(nu2, nu1)
      self.assertTrue(bool(jnp.all(nu1 != 0.0)))

  def test_idle_aware_active_expert_zero_grad_nonzero_param_keeps_kahan_residual(self):
    params = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    grads1 = {"moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    opt = self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.0)
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    # Expert 0 is active overall, but entry [0, 0, 0] has g == 0 while p != 0.
    grads2 = {"moe_block": {"MoeBlock_0": {"wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[0, 0, 0].set(0.0)}}}

    updates2, state2 = opt.update(grads2, state1, params1)

    nu1 = state1.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    mu2 = state2.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu2 = state2.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="zero_grad_entry_gets_zero_mu_and_update"):
      self.assertEqual(float(mu2[0, 0, 0]), 0.0)
      self.assertEqual(float(upd2[0, 0, 0]), 0.0)
    with self.subTest(name="nonzero_param_keeps_kahan_residual"):
      self.assertNotEqual(float(nu1[0, 0, 0]), 0.0)
      self.assertEqual(float(nu2[0, 0, 0]), float(nu1[0, 0, 0]))

  def test_kahan_update_zero_param_zero_mu_nonzero_update_keeps_residual(self):
    # pylint: disable=protected-access
    p = jnp.zeros((2,), jnp.bfloat16)
    r = jnp.zeros((2,), jnp.bfloat16)
    u = jnp.array([1.0, 0.0], jnp.bfloat16)
    m = jnp.zeros((2,), jnp.bfloat16)

    # Tiny step size produces a non-zero residual even when the bf16 delta rounds to 0 or stays exact.
    upd, new_r = optimizers._kahan_update(u, r, p, step_size=1e-5, m=m)

    with self.subTest(name="active_zero_weight_accumulates_step_or_residual"):
      self.assertAlmostEqual(float(upd[0]) + float(new_r[0]), 1e-5, delta=1e-7)
    with self.subTest(name="masked_zero_weight_keeps_zero_residual"):
      self.assertEqual(float(upd[1]), 0.0)
      self.assertEqual(float(new_r[1]), 0.0)

  def test_kahan_update_with_first_moment_distinguishes_idle_from_nm_masked(self):
    # pylint: disable=protected-access
    p = jnp.array([0.0, 0.0, 1.0], jnp.bfloat16)
    r = jnp.array([1e-3, 1e-3, 0.01], jnp.bfloat16)
    u = jnp.zeros((3,), jnp.bfloat16)
    m = jnp.array([1.0, 0.0, 1.0], jnp.bfloat16)

    upd, new_r = optimizers._kahan_update(u, r, p, step_size=1e-3, m=m)

    with self.subTest(name="idle_zero_weight_with_nonzero_mu_keeps_residual"):
      self.assertEqual(float(upd[0]), 0.0)
      self.assertEqual(float(new_r[0]), float(r[0]))
    with self.subTest(name="nm_masked_zero_weight_with_zero_mu_zeroes_prior_residual"):
      self.assertEqual(float(upd[1]), 0.0)
      self.assertEqual(float(new_r[1]), 0.0)
    with self.subTest(name="idle_nonzero_weight_does_not_flush_large_residual"):
      self.assertEqual(float(upd[2]), 0.0)
      self.assertEqual(float(new_r[2]), float(r[2]))

  def test_idle_aware_kahan_zeroes_prior_residual_when_masked_and_keeps_idle_zero_weight(self):
    params = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    grads1 = {"moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    opt = self._idle_aware_opt(rounding="kahan", lr=1e-3)
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    # Zero both [0, 0, 0] (newly N:M-masked on active expert 0) and [1, 0, 0] (zero weight on idle expert 1).
    params1_with_zeros = {
        "moe_block": {
            "MoeBlock_0": {"wi_0": params1["moe_block"]["MoeBlock_0"]["wi_0"].at[0, 0, 0].set(0.0).at[1, 0, 0].set(0.0)}
        }
    }
    grads2 = {
        "moe_block": {
            "MoeBlock_0": {
                "wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[0, 0, 0].set(0.0).at[1].set(0.0),
            }
        }
    }

    updates2, state2 = opt.update(grads2, state1, params1_with_zeros)

    mu1 = state1.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu1 = state1.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    mu2 = state2.mu["moe_block"]["MoeBlock_0"]["wi_0"]
    nu2 = state2.nu["moe_block"]["MoeBlock_0"]["wi_0"]
    upd2 = updates2["moe_block"]["MoeBlock_0"]["wi_0"]
    with self.subTest(name="step1_built_nonzero_residual_on_both_entries"):
      self.assertNotEqual(float(nu1[0, 0, 0]), 0.0)
      self.assertNotEqual(float(nu1[1, 0, 0]), 0.0)
      self.assertNotEqual(float(mu1[1, 0, 0]), 0.0)
    with self.subTest(name="newly_nm_masked_entry_zeroes_prior_residual"):
      self.assertEqual(float(mu2[0, 0, 0]), 0.0)
      self.assertEqual(float(upd2[0, 0, 0]), 0.0)
      self.assertEqual(float(nu2[0, 0, 0]), 0.0)
    with self.subTest(name="idle_zero_weight_with_nonzero_mu_preserves_residual"):
      self.assertEqual(float(upd2[1, 0, 0]), 0.0)
      self.assertEqual(float(mu2[1, 0, 0]), float(mu1[1, 0, 0]))
      self.assertEqual(float(nu2[1, 0, 0]), float(nu1[1, 0, 0]))

  def test_idle_aware_with_moe_expert_lr_multiplier(self):
    params, grads = self._moe_params_and_grads()
    grads["moe_block"]["MoeBlock_0"]["wi_0"] = grads["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0)
    base_opt = self._idle_aware_opt(beta1=0.0, moe_expert_lr_multiplier=1.0)
    base_updates, _ = base_opt.update(grads, base_opt.init(params), params)
    scaled_opt = self._idle_aware_opt(beta1=0.0, moe_expert_lr_multiplier=3.0)

    scaled_updates, _ = scaled_opt.update(grads, scaled_opt.init(params), params)

    with self.subTest(name="active_expert_scaled_3x"):
      np.testing.assert_allclose(
          scaled_updates["moe_block"]["MoeBlock_0"]["wi_0"][0],
          3.0 * base_updates["moe_block"]["MoeBlock_0"]["wi_0"][0],
          rtol=1e-6,
      )
    with self.subTest(name="idle_expert_stays_zero"):
      np.testing.assert_array_equal(
          scaled_updates["moe_block"]["MoeBlock_0"]["wi_0"][1],
          jnp.zeros_like(scaled_updates["moe_block"]["MoeBlock_0"]["wi_0"][1]),
      )
    with self.subTest(name="non_expert_unchanged"):
      np.testing.assert_array_equal(
          scaled_updates["attention"]["out"]["kernel"], base_updates["attention"]["out"]["kernel"]
      )

  def test_idle_aware_with_weight_decay_mask(self):
    params = {
        "moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}},
        "attention": {"out": {"kernel": jnp.ones((4, 8), jnp.bfloat16)}},
    }
    grads1 = {
        "moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.bfloat16)}},
        "attention": {"out": {"kernel": -jnp.ones((4, 8), jnp.bfloat16)}},
    }
    wd_mask = {
        "moe_block": {"MoeBlock_0": {"wi_0": True}},
        "attention": {"out": {"kernel": False}},
    }
    opt = self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.1, mask=wd_mask)
    no_wd_opt = self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.0)
    updates1, state1 = opt.update(grads1, opt.init(params), params)
    params1 = optax.apply_updates(params, updates1)
    _, no_wd_state1 = no_wd_opt.update(grads1, no_wd_opt.init(params), params)
    grads2 = {
        "moe_block": {"MoeBlock_0": {"wi_0": grads1["moe_block"]["MoeBlock_0"]["wi_0"].at[1].set(0.0)}},
        "attention": {"out": {"kernel": grads1["attention"]["out"]["kernel"]}},
    }
    no_wd_updates2, no_wd_state2 = no_wd_opt.update(grads2, no_wd_state1, params1)

    updates2, state2 = opt.update(grads2, state1, params1)

    with self.subTest(name="unmasked_attention_matches_zero_wd"):
      np.testing.assert_array_equal(updates2["attention"]["out"]["kernel"], no_wd_updates2["attention"]["out"]["kernel"])
      np.testing.assert_array_equal(
          state2.nu["attention"]["out"]["kernel"], no_wd_state2.nu["attention"]["out"]["kernel"]
      )
    with self.subTest(name="active_expert_receives_weight_decay"):
      self.assertFalse(
          jnp.allclose(
              state2.nu["moe_block"]["MoeBlock_0"]["wi_0"][0], no_wd_state2.nu["moe_block"]["MoeBlock_0"]["wi_0"][0]
          )
      )
    with self.subTest(name="idle_expert_skips_weight_decay_and_preserves_state"):
      np.testing.assert_array_equal(
          updates2["moe_block"]["MoeBlock_0"]["wi_0"][1],
          jnp.zeros_like(updates2["moe_block"]["MoeBlock_0"]["wi_0"][1]),
      )
      np.testing.assert_array_equal(
          state2.mu["moe_block"]["MoeBlock_0"]["wi_0"][1], state1.mu["moe_block"]["MoeBlock_0"]["wi_0"][1]
      )
      np.testing.assert_array_equal(
          state2.nu["moe_block"]["MoeBlock_0"]["wi_0"][1], state1.nu["moe_block"]["MoeBlock_0"]["wi_0"][1]
      )

  def test_idle_aware_with_skip_step_on_spikes(self):
    params = {"moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((2, 4, 8), jnp.bfloat16)}}}
    grads = {"moe_block": {"MoeBlock_0": {"wi_0": -jnp.ones((2, 4, 8), jnp.float32)}}}
    opt = optimizers.skip_step_on_spikes(
        self._idle_aware_opt(rounding="kahan", lr=1e-3, weight_decay=0.1), interval=4, scaling_factor=3.0
    )
    step_fn = jax.jit(opt.update)
    state = opt.init(params)
    _, state = step_fn(grads, state, params, loss=jnp.array(1.0), grad_norm=jnp.array(1.0))
    _, state = step_fn(grads, state, params, loss=jnp.array(1.0), grad_norm=jnp.array(1.0))
    _, state_before_spike = step_fn(grads, state, params, loss=jnp.array(1.0), grad_norm=jnp.array(1.0))

    updates, state_after_spike = step_fn(
        grads, state_before_spike, params, loss=jnp.array(100.0), grad_norm=jnp.array(1.0)
    )

    with self.subTest(name="spike_skipped_with_bf16_zeros"):
      self.assertTrue(bool(state_after_spike["is_skipped"]))
      self.assertEqual(updates["moe_block"]["MoeBlock_0"]["wi_0"].dtype, jnp.bfloat16)
      np.testing.assert_array_equal(updates["moe_block"]["MoeBlock_0"]["wi_0"], jnp.zeros((2, 4, 8), jnp.bfloat16))
    with self.subTest(name="inner_mu_and_nu_preserved"):
      np.testing.assert_array_equal(
          state_after_spike["inner_state"].mu["moe_block"]["MoeBlock_0"]["wi_0"],
          state_before_spike["inner_state"].mu["moe_block"]["MoeBlock_0"]["wi_0"],
      )
      np.testing.assert_array_equal(
          state_after_spike["inner_state"].nu["moe_block"]["MoeBlock_0"]["wi_0"],
          state_before_spike["inner_state"].nu["moe_block"]["MoeBlock_0"]["wi_0"],
      )

  def test_idle_aware_nnx_optimizer_sharded_4_devices(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for 4-device sharded MoE optimizer test.")

    class _RoutedBlock(nnx.Module):

      def __init__(self):
        self.wi_0 = nnx.Param(jnp.ones((4, 8, 8), jnp.bfloat16), out_sharding=("expert", "fsdp", None))

    class _MoeContainer(nnx.Module):

      def __init__(self):
        self.MoeBlock_0 = _RoutedBlock()  # pylint: disable=invalid-name

    class _ShardedToy(nnx.Module):

      def __init__(self):
        self.moe_block = _MoeContainer()
        self.dense = nnx.Param(jnp.ones((8, 8), jnp.bfloat16), out_sharding=("fsdp", None))

    mesh = jax.sharding.Mesh(np.array(devices[:4]).reshape((2, 2)), axis_names=("expert", "fsdp"))
    tx = self._idle_aware_opt(rounding="kahan", lr=1e-2, weight_decay=0.1)
    grad1_wi0 = -jnp.arange(1, 4 * 8 * 8 + 1, dtype=jnp.float32).reshape(4, 8, 8) / 100.0
    grad1_dense = -jnp.ones((8, 8), jnp.float32)
    # Step 2: experts 2 and 3 (the entire second "expert" mesh shard) are idle.
    grad2_wi0 = grad1_wi0.at[2:].set(0.0)

    # Unsharded reference on pure pytrees.
    ref_params = {
        "moe_block": {"MoeBlock_0": {"wi_0": jnp.ones((4, 8, 8), jnp.bfloat16)}},
        "dense": jnp.ones((8, 8), jnp.bfloat16),
    }
    ref_g1 = {"moe_block": {"MoeBlock_0": {"wi_0": grad1_wi0}}, "dense": grad1_dense}
    ref_g2 = {"moe_block": {"MoeBlock_0": {"wi_0": grad2_wi0}}, "dense": grad1_dense}
    ref_u1, ref_s1 = tx.update(ref_g1, tx.init(ref_params), ref_params)
    ref_p1 = optax.apply_updates(ref_params, ref_u1)
    ref_u2, ref_s2 = tx.update(ref_g2, ref_s1, ref_p1)
    ref_p2 = optax.apply_updates(ref_p1, ref_u2)

    expert_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", "fsdp"))
    dense_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp"))

    def _build_sharded_grads(wi0_val, dense_val):
      """Maps `nnx.state(model, nnx.Param)` to sharded gradients preserving nested `nnx.State` structure."""

      def _leaf(path, _):
        name = jax.tree_util.keystr(path)
        if "wi_0" in name:
          return jax.device_put(wi0_val, expert_sharding)
        return jax.device_put(dense_val, dense_sharding)

      return jax.tree_util.tree_map_with_path(_leaf, nnx.state(model, nnx.Param))

    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      model = _ShardedToy()
      optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
      step_fn = nnx.jit(lambda m, o, g: o.update(m, g))
      step_fn(model, optimizer, _build_sharded_grads(grad1_wi0, grad1_dense))
      wi0_after_step1 = np.asarray(jax.device_get(model.moe_block.MoeBlock_0.wi_0[...]))
      state_after_step1 = {path: np.asarray(jax.device_get(x)) for path, x in _opt_state_leaves(optimizer)}
      sharded_g2 = _build_sharded_grads(grad2_wi0, grad1_dense)

      step_fn(model, optimizer, sharded_g2)

    wi0_after_step2 = np.asarray(jax.device_get(model.moe_block.MoeBlock_0.wi_0[...]))
    dense_after_step2 = np.asarray(jax.device_get(model.dense[...]))
    state_after_step2 = dict(_opt_state_leaves(optimizer))
    mu_key = next(k for k in state_after_step2 if "mu" in k and "wi_0" in k)
    nu_key = next(k for k in state_after_step2 if "nu" in k and "wi_0" in k)
    with self.subTest(name="sharding_preserved"):
      self.assertEqual(model.moe_block.MoeBlock_0.wi_0[...].sharding, expert_sharding)
      self.assertEqual(state_after_step2[mu_key].sharding, expert_sharding)
      self.assertEqual(state_after_step2[nu_key].sharding, expert_sharding)
    with self.subTest(name="idle_shard_unchanged"):
      np.testing.assert_array_equal(wi0_after_step2[2:], wi0_after_step1[2:])
      np.testing.assert_array_equal(
          np.asarray(jax.device_get(state_after_step2[mu_key]))[2:], state_after_step1[mu_key][2:]
      )
      np.testing.assert_array_equal(
          np.asarray(jax.device_get(state_after_step2[nu_key]))[2:], state_after_step1[nu_key][2:]
      )
    with self.subTest(name="matches_unsharded_reference"):
      np.testing.assert_allclose(
          wi0_after_step2.astype(np.float32),
          np.asarray(ref_p2["moe_block"]["MoeBlock_0"]["wi_0"], np.float32),
          rtol=0,
          atol=0,
      )
      np.testing.assert_allclose(
          dense_after_step2.astype(np.float32), np.asarray(ref_p2["dense"], np.float32), rtol=0, atol=0
      )
      np.testing.assert_allclose(
          np.asarray(jax.device_get(state_after_step2[nu_key]), np.float32),
          np.asarray(ref_s2.nu["moe_block"]["MoeBlock_0"]["wi_0"], np.float32),
          rtol=1e-5,
          atol=1e-5,
      )


class TrainableParametersMaskTest(parameterized.TestCase):
  """Tests for the trainable parameters mask functionality via get_optimizer"""

  def test_get_optimizer_with_trainable_mask(self):
    """Test get_optimizer with a valid trainable_parameters_mask."""
    argv = [
        "",
        get_test_config_path(),
        "run_name=test_with_trainable_mask",
        "trainable_parameters_mask=['.*indexer.*', 'layer_norm']",
    ]
    config = pyconfig.initialize(argv)

    # Use a constant learning rate > 0 to ensure non-zero updates
    def learning_rate_schedule(step):
      return 1.0

    opt = optimizers.get_optimizer(config, learning_rate_schedule)

    # We can test the optimizer by creating some dummy params and gradients
    # and checking if the updates are zeroed out for non-trainable parameters.
    params = {
        "layer1": {"kernel": jax.numpy.ones((2, 2)), "indexer": jax.numpy.ones((2, 2))},
        "layer2": {"layer_norm": {"scale": jax.numpy.ones((2, 2))}},
        "layer3": {"ln": {"scale": jax.numpy.ones((2, 2))}},
    }

    # Give some non-zero gradients
    grads = jax.tree_util.tree_map(lambda x: jax.numpy.ones_like(x) * 0.5, params)

    # Initialize optimizer state
    opt_state = opt.init(params)

    # Compute updates
    updates, _ = opt.update(grads, opt_state, params)

    # 'layer1/kernel' doesn't match the trainable mask, so it should be frozen (update == 0)
    self.assertTrue(jax.numpy.all(updates["layer1"]["kernel"] == 0))
    # 'layer3/ln/scale' doesn't match the trainable mask, so it should be frozen (update == 0)
    self.assertTrue(jax.numpy.all(updates["layer3"]["ln"]["scale"] == 0))
    # 'layer1/indexer' matches, so it should be trained (update != 0)
    self.assertFalse(jax.numpy.all(updates["layer1"]["indexer"] == 0))
    # 'layer2/layer_norm/scale' matches, so it should be trained (update != 0)
    self.assertFalse(jax.numpy.all(updates["layer2"]["layer_norm"]["scale"] == 0))

  def test_get_optimizer_without_trainable_mask(self):
    """Test get_optimizer when trainable_parameters_mask is empty."""
    argv = ["", get_test_config_path(), "run_name=test", "trainable_parameters_mask=[]"]
    config = pyconfig.initialize(argv)

    # Use a constant learning rate > 0 to ensure non-zero updates
    def learning_rate_schedule(step):
      return 1.0

    opt = optimizers.get_optimizer(config, learning_rate_schedule)

    params = {"layer1": {"kernel": jax.numpy.ones((2, 2))}}
    grads = {"layer1": {"kernel": jax.numpy.ones((2, 2)) * 0.5}}

    opt_state = opt.init(params)
    updates, _ = opt.update(grads, opt_state, params)

    # When no trainable mask is provided, nothing is frozen by this mechanism
    self.assertFalse(jax.numpy.all(updates["layer1"]["kernel"] == 0))

  def test_get_optimizer_with_frozen_parameters_mask(self):
    """Test get_optimizer with frozen_parameters_mask (blacklist) and AdamW weight decay."""
    argv = [
        "",
        get_test_config_path(),
        "run_name=test_with_frozen_mask",
        "frozen_parameters_mask=['.*embed.*', 'layer3/.*']",
        "adam_weight_decay=0.1",
    ]
    config = pyconfig.initialize(argv)

    opt = optimizers.get_optimizer(config, lambda step: 1.0)
    params = {
        "embed": {"embedding": jax.numpy.ones((2, 2))},
        "layer1": {"kernel": jax.numpy.ones((2, 2))},
        "layer3": {"ln": {"scale": jax.numpy.ones((2, 2))}},
    }
    grads = jax.tree_util.tree_map(lambda x: jax.numpy.ones_like(x) * 0.5, params)

    opt_state = opt.init(params)
    updates, _ = opt.update(grads, opt_state, params)

    self.assertTrue(jax.numpy.all(updates["embed"]["embedding"] == 0))
    self.assertTrue(jax.numpy.all(updates["layer3"]["ln"]["scale"] == 0))
    self.assertFalse(jax.numpy.all(updates["layer1"]["kernel"] == 0))

  def test_get_optimizer_with_combined_trainable_and_frozen_masks(self):
    """Test combining trainable_parameters_mask (whitelist) and frozen_parameters_mask (blacklist)."""
    argv = [
        "",
        get_test_config_path(),
        "run_name=test_combined_masks",
        "trainable_parameters_mask=['layer1/.*', 'layer2/.*']",
        "frozen_parameters_mask=['.*bias.*']",
    ]
    config = pyconfig.initialize(argv)
    opt = optimizers.get_optimizer(config, lambda step: 1.0)

    params = {
        "layer1": {"kernel": jax.numpy.ones((2, 2)), "bias": jax.numpy.ones((2,))},
        "layer2": {"kernel": jax.numpy.ones((2, 2))},
        "layer3": {"kernel": jax.numpy.ones((2, 2))},
    }
    grads = jax.tree_util.tree_map(lambda x: jax.numpy.ones_like(x) * 0.5, params)
    opt_state = opt.init(params)
    updates, _ = opt.update(grads, opt_state, params)

    # Whitelisted and not blacklisted -> trained
    self.assertFalse(jax.numpy.all(updates["layer1"]["kernel"] == 0))
    self.assertFalse(jax.numpy.all(updates["layer2"]["kernel"] == 0))
    # Whitelisted by layer1/.* but overridden by frozen_parameters_mask -> frozen
    self.assertTrue(jax.numpy.all(updates["layer1"]["bias"] == 0))
    # Not in whitelist -> frozen
    self.assertTrue(jax.numpy.all(updates["layer3"]["kernel"] == 0))

  def test_nnx_optimizer_with_trainable_param_filter_avoids_partition_state(self):
    """Pre-filtered `wrt` avoids PartitionState wrappers and emits no spurious freeze warning."""

    class _TwoLayerModule(nnx.Module):

      def __init__(self):
        self.frozen_linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
        self.trainable_linear = nnx.Linear(2, 2, rngs=nnx.Rngs(1))

    argv = [
        "",
        get_test_config_path(),
        "run_name=test_nnx_wrt_filter",
        "frozen_parameters_mask=['frozen_linear']",
        "adam_weight_decay=0.1",
    ]
    config = pyconfig.initialize(argv)
    model = _TwoLayerModule()
    tx = optimizers.get_optimizer(config, lambda step: 0.1, model=model)
    wrt = optimizers.get_trainable_param_filter(config)
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      nnx_opt = nnx.Optimizer(model, tx, wrt=wrt)
      mock_warning.assert_not_called()

    # Because wrt pre-filtered out frozen_linear, opt_state should be a direct AdamW tuple, not PartitionState.
    self.assertNotIsInstance(nnx_opt.opt_state, optax.transforms.PartitionState)
    opt_state_pure = nnx.as_pure(nnx_opt.opt_state)
    self.assertIn("trainable_linear", opt_state_pure[0].mu)
    self.assertNotIn("frozen_linear", opt_state_pure[0].mu)

    frozen_before = model.frozen_linear.kernel.get_value().copy()
    trainable_before = model.trainable_linear.kernel.get_value().copy()
    grads = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 0.5, nnx.state(model, wrt))
    nnx_opt.update(model, grads)

    np.testing.assert_array_equal(model.frozen_linear.kernel.get_value(), frozen_before)
    self.assertFalse(jnp.allclose(model.trainable_linear.kernel.get_value(), trainable_before))

  @parameterized.product(
      muon_type=("optax_muon", "maxtext_muon", "split_muon"),
      pre_filter=(True, False),
  )
  def test_muon_with_parameter_freezing(self, muon_type, pre_filter):
    """All three Muon variants work with parameter freezing for both pre-filtered (`wrt`) and unfiltered callers."""

    class _MuonFreezeModel(nnx.Module):

      def __init__(self):
        self.frozen_block = nnx.Dict(kernel=nnx.Param(jnp.ones((4, 4), dtype=jnp.float32)))
        self.trainable_block = nnx.Dict(
            kernel=nnx.Param(jnp.ones((4, 4), dtype=jnp.float32)),
            scale=nnx.Param(jnp.ones((4,), dtype=jnp.float32)),
        )

    extra = [
        f"muon_type={muon_type}",
        "opt_type=muon",
        "muon_weight_decay=0.1",
        "adam_weight_decay=0.1",
        "frozen_parameters_mask=['frozen_block']",
    ]
    if muon_type in ("optax_muon", "split_muon"):
      extra.append("muon_use_all_to_all=False")
    config = pyconfig.initialize(["", get_test_config_path(), "run_name=test_muon_freeze", *extra])
    model = _MuonFreezeModel()
    frozen_before = model.frozen_block.kernel[...].copy()
    trainable_k_before = model.trainable_block.kernel[...].copy()
    trainable_s_before = model.trainable_block.scale[...].copy()

    tx = optimizers.get_optimizer(config, lambda step: 0.1, model=model)
    wrt = optimizers.get_trainable_param_filter(config) if pre_filter else nnx.Param
    nnx_opt = nnx.Optimizer(model, tx, wrt=wrt)

    if pre_filter:
      slots = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(nnx.state(nnx_opt))]
      self.assertFalse([s for s in slots if "frozen_block" in s], slots)

    grads = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 0.5, nnx.state(model, wrt))
    nnx_opt.update(model, grads)

    np.testing.assert_array_equal(model.frozen_block.kernel[...], frozen_before)
    self.assertFalse(jnp.allclose(model.trainable_block.kernel[...], trainable_k_before))
    self.assertFalse(jnp.allclose(model.trainable_block.scale[...], trainable_s_before))

  def test_untrainable_param_coexists_with_wrt_pre_filtered_freeze_mask(self):
    """UntrainableParam (`freeze_params`) and `wrt`-filtered regex freeze masks compose without collision."""
    model = _WeightDecayModel()
    config = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "run_name=test_untrainable_wrt_coexist",
            "opt_type=adamw",
            "adam_weight_decay=0.5",
            "trainable_parameters_mask=['kernel','bound_scale']",
        ]
    )
    tx = optimizers.get_optimizer(config, lambda step: 1.0, model=model)
    wrt = optimizers.get_trainable_param_filter(config)
    optimizer = nnx.Optimizer(model, tx, wrt=wrt)
    optimizer.update(model, jax.tree_util.tree_map(jnp.zeros_like, nnx.state(model, wrt)))

    self.assertFalse(jnp.array_equal(model.decoder.layer.kernel[...], jnp.ones((2, 2))))
    self.assertTrue(jnp.array_equal(model.decoder.layer.frozen_kernel[...], jnp.ones((2, 2))))
    self.assertEqual(float(model.bound_scale[...]), 3.0)

  def test_partitioned_freeze_state_handles_sliced_trainable_only_updates(self):
    """Sliced trainable-only updates (as in HostOffloadedOptimizer._update_selective) still match PartitionState."""
    config = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "run_name=test_sliced_partition_update",
            "opt_type=adamw",
            "adam_weight_decay=0.1",
            "frozen_parameters_mask=['frozen_layer']",
        ]
    )
    opt = optimizers.get_optimizer(config, lambda step: 0.1)
    all_params = {
        "frozen_layer": {"kernel": jnp.ones((2, 2))},
        "trainable_layer": {"kernel": jnp.ones((2, 2))},
    }
    state = opt.init(all_params)
    self.assertIsInstance(state, optax.transforms.PartitionState)

    # Slice to a trainable-only subtree (zero frozen leaves), matching selective host offload updates.
    sliced_params = {"trainable_layer": all_params["trainable_layer"]}
    sliced_grads = {"trainable_layer": {"kernel": jnp.ones((2, 2)) * 0.5}}
    sliced_trainable_inner = state.inner_states["trainable"].inner_state
    sliced_state = optax.transforms.PartitionState(
        inner_states={
            "frozen": state.inner_states["frozen"],
            "trainable": optax.MaskedState(
                inner_state=(
                    optax.ScaleByAdamState(
                        count=sliced_trainable_inner[0].count,
                        mu={"trainable_layer": sliced_trainable_inner[0].mu["trainable_layer"]},
                        nu={"trainable_layer": sliced_trainable_inner[0].nu["trainable_layer"]},
                    ),
                    *sliced_trainable_inner[1:],
                )
            ),
        }
    )
    updates, new_state = opt.update(sliced_grads, sliced_state, sliced_params)
    self.assertIsInstance(new_state, optax.transforms.PartitionState)
    self.assertFalse(jnp.all(updates["trainable_layer"]["kernel"] == 0))

  def test_get_optimizer_with_trainable_mask_and_skip_step_on_spikes(self):
    """get_optimizer keeps opt_state['is_skipped'] at top level when masking parameters."""
    argv = [
        "",
        get_test_config_path(),
        "run_name=test_mask_and_skip",
        "trainable_parameters_mask=['.*indexer.*']",
        "skip_step_on_spikes=True",
        "skip_step_interval=4",
        "skip_step_scaling_factor=1.0",
    ]
    config = pyconfig.initialize(argv)
    opt = optimizers.get_optimizer(config, lambda _: 1.0)

    params = {"indexer": jnp.ones((2, 2)), "kernel": jnp.ones((2, 2))}
    grads = {"indexer": jnp.ones((2, 2)) * 0.5, "kernel": jnp.ones((2, 2)) * 0.5}
    opt_state = opt.init(params)

    self.assertIsInstance(opt_state, dict)
    self.assertIn("is_skipped", opt_state)
    self.assertIsInstance(opt_state["inner_state"], optax.PartitionState)
    inner_states = opt_state["inner_state"].inner_states
    self.assertIsInstance(inner_states["frozen"], optax.MaskedState)
    self.assertIsInstance(inner_states["frozen"].inner_state, optax.EmptyState)
    self.assertIsInstance(inner_states["trainable"], optax.MaskedState)
    self.assertIsInstance(inner_states["trainable"].inner_state[0].mu["kernel"], optax.MaskedNode)

    normal_kwargs = {"loss": jnp.array(1.0), "grad_norm": jnp.array(1.0)}
    for _ in range(2):
      updates, opt_state = opt.update(grads, opt_state, params, **normal_kwargs)
      self.assertFalse(bool(opt_state["is_skipped"]))
      self.assertFalse(bool(jnp.all(updates["indexer"] == 0)))
      self.assertTrue(bool(jnp.all(updates["kernel"] == 0)))

    spike_kwargs = {"loss": jnp.array(100.0), "grad_norm": jnp.array(1.0)}
    updates, opt_state = opt.update(grads, opt_state, params, **spike_kwargs)
    self.assertTrue(bool(opt_state["is_skipped"]))
    self.assertTrue(bool(jnp.all(updates["indexer"] == 0)))
    self.assertTrue(bool(jnp.all(updates["kernel"] == 0)))

  def test_apply_trainable_parameters_mask_warns_on_empty_or_full_freeze(self):
    """apply_trainable_parameters_mask logs warnings at WARNING level when 0 or all params freeze."""
    params = {"indexer": jnp.ones((2, 2)), "kernel": jnp.ones((2, 2))}

    cfg_none_frozen = pyconfig.initialize(
        ["", get_test_config_path(), "run_name=test_warn_none", "trainable_parameters_mask=['.*']"]
    )
    opt_none_frozen = optimizers.apply_trainable_parameters_mask(optax.sgd(0.1), cfg_none_frozen)
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      opt_none_frozen.init(params)
      mock_warning.assert_called_once()
      self.assertIn("froze nothing", mock_warning.call_args[0][0])

    cfg_all_frozen = pyconfig.initialize(
        ["", get_test_config_path(), "run_name=test_warn_all", "trainable_parameters_mask=['nonexistent']"]
    )
    opt_all_frozen = optimizers.apply_trainable_parameters_mask(optax.sgd(0.1), cfg_all_frozen)
    with patch.object(optimizers.max_logging, "warning") as mock_warning:
      opt_all_frozen.init(params)
      mock_warning.assert_called_once()
      self.assertIn("froze EVERY parameter", mock_warning.call_args[0][0])


class _WeightDecayModel(nnx.Module):
  """Names follow the Muon rules: `kernel` is a matrix, `scale` is excluded from Muon."""

  def __init__(self):
    layer = nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2))), frozen_kernel=UntrainableParam(jnp.ones((2, 2))))
    self.decoder = nnx.Dict(layer=layer)
    self.bound_scale = UntrainableParam(jnp.asarray(3.0, jnp.float32))


class UntrainableParamWeightDecayTest(parameterized.TestCase):
  """Zero gradients leave weight decay as the only force on a weight, so only a real freeze holds it in place."""

  def _config(self, *extra):
    argv = ["", get_test_config_path(), "run_name=test_untrainable_decay", "adam_weight_decay=0.5", *extra]
    return pyconfig.initialize(argv)

  def _apply_zero_grads(self, model, tx):
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    optimizer.update(model, jax.tree_util.tree_map(jnp.zeros_like, nnx.state(model, nnx.Param)))
    return optimizer

  def _assert_untrainable_unchanged(self, model, optimizer, kernel_moved=True):
    self.assertEqual(kernel_moved, not jnp.array_equal(model.decoder.layer.kernel[...], jnp.ones((2, 2))))
    self.assertTrue(jnp.array_equal(model.decoder.layer.frozen_kernel[...], jnp.ones((2, 2))))
    self.assertEqual(float(model.bound_scale[...]), 3.0)
    slots = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(nnx.state(optimizer))]
    self.assertEqual(kernel_moved, bool([s for s in slots if "'kernel'" in s]), slots)
    self.assertFalse([s for s in slots if "frozen_kernel" in s or "bound_scale" in s], slots)

  @parameterized.named_parameters(
      ("adamw", "opt_type=adamw"),
      ("adam_pax", "opt_type=adam_pax"),
  )
  def test_adam_weight_decay_skips_untrainable(self, opt_type):
    model = _WeightDecayModel()
    tx = optimizers.get_optimizer(self._config(opt_type), lambda step: 1.0, model)
    self._assert_untrainable_unchanged(model, self._apply_zero_grads(model, tx))

  def test_muon_weight_decay_skips_untrainable(self):
    model = _WeightDecayModel()
    config = self._config("opt_type=muon", "muon_type=maxtext_muon", "muon_weight_decay=0.5")
    tx = optimizers.get_optimizer(config, lambda step: 1.0, model)
    self._assert_untrainable_unchanged(model, self._apply_zero_grads(model, tx))

  @parameterized.named_parameters(
      ("whitelist_names_untrainable", "trainable_parameters_mask=['kernel','bound_scale']", True),
      ("whitelist_excludes_everything_else", "trainable_parameters_mask=['bound_scale']", False),
  )
  def test_trainable_parameters_mask_cannot_unfreeze(self, mask, kernel_moved):
    model = _WeightDecayModel()
    tx = optimizers.get_optimizer(self._config("opt_type=adamw", mask), lambda step: 1.0, model)
    self._assert_untrainable_unchanged(model, self._apply_zero_grads(model, tx), kernel_moved)

  def test_frozen_paths_survive_inject_hyperparams(self):
    model = _WeightDecayModel()
    config = self._config("opt_type=adamw")
    frozen_paths = optimizers.untrainable_paths(model)

    def factory(learning_rate):
      return optimizers.get_optimizer(config, learning_rate, frozen_paths=frozen_paths)

    tx = optax.inject_hyperparams(factory)(learning_rate=1.0)
    self._assert_untrainable_unchanged(model, self._apply_zero_grads(model, tx))

  def test_freeze_covers_a_weight_whose_value_is_a_pytree(self):
    model = nnx.Dict(quantized=nnx.Param({"qvalue": jnp.ones(2), "scale": jnp.ones(1)}), kernel=nnx.Param(jnp.ones(2)))
    tx = optimizers.freeze_params(optax.adamw(1.0, weight_decay=0.5), frozenset({"quantized"}))
    optimizer = self._apply_zero_grads(model, tx)

    self.assertTrue(jnp.array_equal(model.kernel[...], jnp.full(2, 0.5)))
    for value in model.quantized.get_value().values():
      self.assertTrue(jnp.array_equal(value, jnp.ones_like(value)))
    slots = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(nnx.state(optimizer))]
    self.assertFalse([s for s in slots if "quantized" in s], slots)

  def test_no_untrainable_params_leaves_optimizer_state_unchanged(self):
    params = {"kernel": jnp.ones((2, 2))}
    config = self._config("opt_type=adamw")
    wrapped = optimizers.get_optimizer(config, lambda step: 1.0, nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2)))))
    plain = optimizers.get_optimizer(config, lambda step: 1.0)
    self.assertEqual(jax.tree_util.tree_structure(wrapped.init(params)), jax.tree_util.tree_structure(plain.init(params)))

  def test_untrainable_param_without_freeze_raises_at_init(self):
    model = _WeightDecayModel()
    tx = optimizers.get_optimizer(self._config("opt_type=adamw"), lambda step: 1.0)
    with self.assertRaisesRegex(ValueError, "UntrainableParam weights would be trained"):
      nnx.Optimizer(model, tx, wrt=nnx.Param)

  def test_untrainable_paths_is_empty_for_none_and_models_without_them(self):
    self.assertEqual(optimizers.untrainable_paths(None), frozenset())
    self.assertEqual(optimizers.untrainable_paths(nnx.Dict(kernel=nnx.Param(jnp.ones(1)))), frozenset())

  def test_partition_specs_mirror_optimizer_state_of_frozen_weights(self):
    """Tunix's `PeftTrainer._shard_optimizer` maps the optimizer state against `nnx.get_partition_spec` of it."""
    model = nnx.Dict(
        kernel=nnx.Param(jnp.ones((2, 2)), sharding=("embed", None)),
        layer_scalar=UntrainableParam(jnp.ones((1,)), sharding=(None,)),
    )
    tx = optimizers.get_optimizer(self._config("opt_type=adamw"), lambda step: 1.0, model)
    state = nnx.state(nnx.Optimizer(model, tx, wrt=nnx.Param), nnx.optimizer.OptState)
    self.assertEqual(jax.tree_util.tree_structure(nnx.get_partition_spec(state)), jax.tree_util.tree_structure(state))


class _Encoder(nnx.Module):
  """A tower and a projector, like `VisionEncoder` and `AudioEncoder`."""

  def __init__(self, freeze):
    self.tower = nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2))))
    self.projector = nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2))))

    if freeze:
      self.tower = freeze_module(self.tower)


class FreezeEncodersTest(parameterized.TestCase):
  """A frozen encoder makes its tower untrainable, so the optimizer leaves the tower alone."""

  def test_freeze_module_converts_every_param(self):
    tower = nnx.Dict(layers=nnx.List([nnx.Linear(2, 2, rngs=nnx.Rngs(0))]), stats=nnx.BatchStat(jnp.zeros(2)))
    tower.scale = nnx.Param(jnp.full(2, 3.0), tag="kept")
    tower.tied = tower.layers[0].kernel

    frozen = freeze_module(tower)

    self.assertIsInstance(frozen.layers[0].kernel, UntrainableParam)
    self.assertIsInstance(frozen.layers[0].bias, UntrainableParam)
    self.assertIs(frozen.tied, frozen.layers[0].kernel)
    self.assertIs(type(frozen.stats), nnx.BatchStat)

    self.assertIsInstance(frozen.scale, UntrainableParam)
    self.assertEqual(frozen.scale.get_metadata()["tag"], "kept")
    np.testing.assert_array_equal(frozen.scale[...], jnp.full(2, 3.0))

  @parameterized.product(freeze=(True, False), wrapped=(False, True))
  def test_weight_decay_respects_the_encoder_freeze(self, freeze, wrapped):
    argv = ["", get_test_config_path(), "run_name=test_freeze_encoders", "opt_type=adamw", "adam_weight_decay=0.5"]
    config = pyconfig.initialize(argv)
    model = nnx.Dict(vision_encoder=_Encoder(freeze), decoder=nnx.Dict(kernel=nnx.Param(jnp.ones((2, 2)))))
    # RL wraps the model in TunixMaxTextAdapter, which keeps it under `base`.
    root = nnx.Dict(base=model) if wrapped else model

    tx = optimizers.get_optimizer(config, lambda step: 1.0, root)
    optimizer = nnx.Optimizer(root, tx, wrt=nnx.Param)
    optimizer.update(root, jax.tree_util.tree_map(jnp.zeros_like, nnx.state(root, nnx.Param)))

    def moved(module):
      return not jnp.array_equal(module.kernel[...], jnp.ones((2, 2)))

    self.assertEqual(moved(model.vision_encoder.tower), not freeze)
    self.assertTrue(moved(model.vision_encoder.projector))
    self.assertTrue(moved(model.decoder))

    slots = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(nnx.state(optimizer))]
    self.assertEqual(not freeze, bool([s for s in slots if "['tower']" in s]), slots)
    self.assertTrue([s for s in slots if "['projector']" in s], slots)

  @parameterized.product(
      encoder=(
          ("qwen3-omni-30b-a3b", encoders.VisionEncoder, "vision_encoder", "Qwen3OmniMoeVisionEncoder_0"),
          ("qwen3-omni-30b-a3b", encoders.AudioEncoder, "audio_encoder", "Qwen3OmniAudioEncoder_0"),
          ("deepseek4.1-flash-mini", encoders.VisionEncoder, "vision_encoder", "DeepSeek41VisionEncoder_0"),
      ),
      freeze=(True, False),
  )
  def test_flag_makes_only_the_tower_of_a_real_encoder_untrainable(self, encoder, freeze):
    model_name, encoder_cls, name, tower_name = encoder
    argv = ["", get_test_config_path(), "run_name=test_freeze_real_encoder", f"model_name={model_name}"]
    config = pyconfig.initialize(argv + [f"freeze_{name}_params={freeze}", "override_model_config=True"])
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    model = nnx.eval_shape(lambda: nnx.Dict(**{name: encoder_cls(config, mesh, rngs=nnx.Rngs(0))}))

    params = {"/".join(map(str, path)) for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Param))}
    tower = {path for path in params if path.startswith(f"{name}/{tower_name}/")}
    self.assertTrue(tower)
    self.assertTrue(params - tower)
    self.assertEqual(optimizers.untrainable_paths(model), tower if freeze else frozenset())


class SkipStepOnSpikesTest(parameterized.TestCase):
  """Tests for the skip_step_on_spikes optimizer wrapper."""

  def _run_spike_test(self, spike_kwargs):
    inner_opt = optax.sgd(0.1)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)

    params = {"x": jnp.array([1.0])}
    opt_state = opt.init(params)

    # Base kwargs for warmup
    base_kwargs = {k: jnp.array(1.0) for k in spike_kwargs.keys()}

    # Step 0: count = 0 < 2, will not skip (count should be >= interval / 2)
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, **base_kwargs)
    self.assertFalse(jnp.all(updates["x"] == 0.0))
    self.assertFalse(opt_state["is_skipped"])

    # Step 1: count = 1 < 2, will not skip. mean=1.0, std=0.0 (count should be >= interval / 2)
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, **base_kwargs)
    self.assertFalse(jnp.all(updates["x"] == 0.0))
    self.assertFalse(opt_state["is_skipped"])

    # Step 2: count = 2. Spike!
    spike_kwargs_jnp = {k: jnp.array(v) for k, v in spike_kwargs.items()}
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, **spike_kwargs_jnp)
    self.assertTrue(jnp.all(updates["x"] == 0.0))
    self.assertTrue(opt_state["is_skipped"])

  def test_skip_step_on_loss_spike(self):
    self._run_spike_test({"loss": 100.0})

  def test_skip_step_on_grad_norm_spike(self):
    self._run_spike_test({"loss": 1.0, "grad_norm": 100.0})

  def test_skip_step_on_both_spike(self):
    self._run_spike_test({"loss": 100.0, "grad_norm": 100.0})

  def test_no_skip_without_kwargs(self):
    inner_opt = optax.sgd(0.1)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)

    params = {"x": jnp.array([1.0])}
    opt_state = opt.init(params)

    # Missing kwargs should act normally
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params)
    self.assertFalse(jnp.all(updates["x"] == 0.0))
    self.assertFalse(opt_state["is_skipped"])
    # Count shouldn't have incremented
    self.assertEqual(opt_state["count"], 0)

  def test_skip_step_on_nan_loss_warmup(self):
    inner_opt = optax.sgd(0.1)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)
    params = {"x": jnp.array([1.0])}
    opt_state = opt.init(params)

    # Step 0 with NaN loss during warmup must be skipped
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, loss=jnp.nan, grad_norm=jnp.float32(1.0))
    self.assertTrue(jnp.all(updates["x"] == 0.0))
    self.assertTrue(opt_state["is_skipped"])
    self.assertEqual(opt_state["count"], 0)
    self.assertFalse(jnp.any(jnp.isnan(opt_state["losses"])))

  def test_skip_step_on_nan_grad_norm_warmup(self):
    inner_opt = optax.sgd(0.1)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)
    params = {"x": jnp.array([1.0])}
    opt_state = opt.init(params)

    # Step 0 with NaN grad_norm during warmup must be skipped
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, loss=jnp.float32(1.0), grad_norm=jnp.nan)
    self.assertTrue(jnp.all(updates["x"] == 0.0))
    self.assertTrue(opt_state["is_skipped"])
    self.assertEqual(opt_state["count"], 0)
    self.assertFalse(jnp.any(jnp.isnan(opt_state["grad_norms"])))

  def test_nan_does_not_poison_rolling_buffer(self):
    inner_opt = optax.sgd(0.1)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)
    params = {"x": jnp.array([1.0])}
    opt_state = opt.init(params)

    # Step 0: NaN occurs
    updates, opt_state = opt.update({"x": jnp.array([1.0])}, opt_state, params, loss=jnp.nan, grad_norm=jnp.nan)
    self.assertTrue(opt_state["is_skipped"])
    self.assertEqual(opt_state["count"], 0)

    # Step 1: Normal step succeeds
    updates, opt_state = opt.update(
        {"x": jnp.array([1.0])}, opt_state, params, loss=jnp.float32(1.0), grad_norm=jnp.float32(1.0)
    )
    self.assertFalse(opt_state["is_skipped"])
    self.assertEqual(opt_state["count"], 1)
    self.assertFalse(jnp.all(updates["x"] == 0.0))

    # Step 2: Normal step succeeds
    updates, opt_state = opt.update(
        {"x": jnp.array([1.0])}, opt_state, params, loss=jnp.float32(1.0), grad_norm=jnp.float32(1.0)
    )
    self.assertFalse(opt_state["is_skipped"])
    self.assertEqual(opt_state["count"], 2)

    # Step 3: Spike is properly detected because rolling stats are finite
    updates, opt_state = opt.update(
        {"x": jnp.array([1.0])}, opt_state, params, loss=jnp.float32(100.0), grad_norm=jnp.float32(1.0)
    )
    self.assertTrue(opt_state["is_skipped"])
    self.assertTrue(jnp.all(updates["x"] == 0.0))

  def test_skipped_step_matches_inner_update_dtype(self):
    # The inner optimizer returns bf16 updates for float32 gradients (as when updates are cast to bf16 params);
    # both `jax.lax.cond` branches must then produce bf16 updates.
    def inner_update(updates, state, params=None):
      del params
      return jax.tree_util.tree_map(lambda g: (-0.1 * g).astype(jnp.bfloat16), updates), state

    inner_opt = optax.GradientTransformation(lambda params: optax.EmptyState(), inner_update)
    opt = optimizers.skip_step_on_spikes(inner_opt, interval=4, scaling_factor=1.0)
    params = {"x": jnp.ones((2,), jnp.bfloat16)}
    grads = {"x": jnp.ones((2,), jnp.float32)}
    opt_state = opt.init(params)
    update = jax.jit(opt.update)
    for loss in (1.0, 1.0, 100.0):  # The last step is a loss spike and is skipped.
      updates, opt_state = update(grads, opt_state, params, loss=jnp.float32(loss), grad_norm=jnp.float32(1.0))
      self.assertEqual(updates["x"].dtype, jnp.bfloat16)
    self.assertTrue(opt_state["is_skipped"])
    self.assertTrue(jnp.all(updates["x"] == 0.0))


class TestMuonLogic(parameterized.TestCase):
  """Tests the granular path transformation functions."""

  def test_is_path_contain_any(self):
    # pylint: disable=protected-access
    self.assertTrue(muon_utils._is_path_contain_any(("a", "b"), ("x", "a", "z")))
    self.assertFalse(muon_utils._is_path_contain_any(("a", "b"), ("x", "y", "z")))

  def test_transform_logic_exclusions(self):
    self.assertIsNone(muon_utils.transform_logic(("layer_0", "bias")))
    self.assertIsNone(muon_utils.transform_logic(("layer_0", "scale")))
    self.assertIsNone(muon_utils.transform_logic(("embedding", "kernel")))
    self.assertIsNone(muon_utils.transform_logic(("layer_0", "attention", "A_log")))

  def test_transform_logic_moe(self):
    path = ("layers_0", "MoeBlock_0", "wi_0")
    result = muon_utils.transform_logic(path)
    self.assertEqual(result.reduction_axis, (-2,))
    self.assertEqual(result.output_axis, (-1,))

  def test_transform_logic_moe_routers(self):
    path = ("layers_0", "MoeBlock_0", "gate", "kernel")
    self.assertEqual(muon_utils.transform_logic(path, include_routers=True), mdn((0,), (-1,)))
    self.assertIsNone(muon_utils.transform_logic(path, include_routers=False))

    path_expert = ("layers_0", "MoeBlock_0", "wi_0")
    self.assertEqual(muon_utils.transform_logic(path_expert, include_routers=False), mdn((-2,), (-1,)))

  def test_transform_logic_attention(self):
    path_out = ("layers_0", "self_attention", "out", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_out), mdn((0, -2), (-1,)))

    path_q = ("layers_0", "self_attention", "query", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_q), mdn((0,), (-2, -1)))

    path_gpt_out = ("layers_0", "GptOssAttention", "out", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_gpt_out), mdn((0, -2), (-1,)))

    path_gpt_q = ("layers_0", "GptOssAttention", "query", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_gpt_q), mdn((0,), (-2, -1)))

    path_qwen3_next_q = ("layers_0", "attention", "attention", "query", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_qwen3_next_q), mdn((0,), (-2, -1)))

    path_qwen3_next_out = ("layers_0", "attention", "attention", "out", "kernel")
    self.assertEqual(muon_utils.transform_logic(path_qwen3_next_out), mdn((0,), (-1,)))

  def test_get_transform_tree(self):
    fake_tree = {"params": {"layer_0": {"kernel": "leaf", "bias": "leaf"}, "MoeBlock_0": {"wi_0": "leaf"}}}
    result = muon_utils.get_transform_tree(fake_tree)
    self.assertEqual(result["params"]["layer_0"]["kernel"], mdn((0,), (-1,)))
    self.assertIsNone(result["params"]["layer_0"]["bias"])

  def test_get_muon_weight_dimension_numbers_nnx(self):
    """Verifies dimension extraction for stateful NNX modules."""

    class MockNNXModel(nnx.Module):
      """Mock NNX Module."""

      def __init__(self, rngs: nnx.Rngs):
        # 1. Standard layer
        self.layer1 = nnx.Linear(2, 4, rngs=rngs)

        # 2. MoE specific naming to trigger transform logic.
        # The logic expects "MoeBlock_0" AND "wi_0"/"wi_1"/"wo" in the path.
        # We nest the linear layer to create the path: ('MoeBlock_0', 'wi_0', 'kernel')
        self.MoeBlock_0 = nnx.Module()
        self.MoeBlock_0.wi_0 = nnx.Linear(4, 2, rngs=rngs)

        # 3. Exclusion case (scaler/scale)
        self.scale = nnx.Param(jnp.ones((1,)))

    # Use eval_shape to create an abstract version of the model.
    model = nnx.eval_shape(lambda: MockNNXModel(rngs=nnx.Rngs(0)))
    config = MagicMock()

    # Extract dimension numbers using the NNX path in muon_utils
    result = muon_utils.get_muon_weight_dimension_numbers(model, config)

    # Verify standard weight path: ('layer1', 'kernel') -> default (0,)
    self.assertEqual(result.layer1.kernel, mdn((0,), (-1,)))

    # Verify MoE weight path: ('MoeBlock_0', 'wi_0', 'kernel') -> (-2,)
    self.assertEqual(result.MoeBlock_0.wi_0.kernel, mdn((-2,), (-1,)))

    # Verify exclusion (scalar/scale)
    self.assertIsNone(result.scale)

  def test_verbose_output_nnx(self):
    """Covers lines 128 and 135-154: _print_structure_debug via verbose=True with NNX model."""

    class SimpleNNXModel(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(2, 4, rngs=rngs)

    model = nnx.eval_shape(lambda: SimpleNNXModel(rngs=nnx.Rngs(0)))
    config = MagicMock()
    muon_utils.get_muon_weight_dimension_numbers(model, config, verbose=True)

  def test_nnx_deepseek_attention_logic(self):
    """Simulates a DeepSeek-like attention structure in NNX."""

    class DeepSeekAttention(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.self_attention = nnx.Module()
        self.self_attention.query = nnx.Param(jnp.ones((8, 4, 2)))
        self.self_attention.out = nnx.Param(jnp.ones((4, 2, 8)))

    # Use eval_shape to create an abstract version of the model.
    model = nnx.eval_shape(lambda: DeepSeekAttention(nnx.Rngs(0)))
    config = MagicMock()
    result = muon_utils.get_muon_weight_dimension_numbers(model, config)

    # Check attention query: [0] -> [-2, -1]
    self.assertEqual(result.self_attention.query, mdn((0,), (-2, -1)))
    # Check attention out: [0, -2] -> [-1]
    self.assertEqual(result.self_attention.out, mdn((0, -2), (-1,)))

  def test_muon_newton_schulz_config(self):
    """Verifies that muon optimizer configures Newton-Schulz parameters correctly based on model and muon_type."""
    model = MagicMock()
    mesh = MagicMock()
    learning_rate_schedule = MagicMock()

    # Case 1: DeepSeek4 Model with MaxText Muon (Auto-configures 10-step schedule)
    argv_ds4 = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=maxtext_muon",
        "model_name=deepseek4-284b",
        "attention=dot_product",
        "muon_use_all_to_all=True",
    ]
    config_ds4 = pyconfig.initialize(argv_ds4)

    with (
        patch.object(optimizers, "get_maxtext_muon_weight_dimension_numbers") as mock_get_smdn,
        patch.object(optimizers, "maxtext_muon") as mock_maxtext_muon,
    ):
      mock_get_smdn.return_value = {"params": {"w": smdn((0,), (-1,))}}
      optimizers.get_optimizer(config_ds4, learning_rate_schedule, model=model, mesh=mesh)
      mock_get_smdn.assert_called_once_with(model, config_ds4, mesh=mesh)
      mock_maxtext_muon.assert_called_once()
      _, kwargs = mock_maxtext_muon.call_args
      self.assertEqual(kwargs["ns_steps"], 10)
      self.assertEqual(len(kwargs["ns_coeffs"]), 10)
      self.assertEqual(kwargs["ns_coeffs"][-1], (2.0, -1.5, 0.5))
      self.assertEqual(kwargs["muon_weight_dimension_numbers"], mock_get_smdn.return_value)
      self.assertTrue(kwargs["use_all_to_all"])

    # Case 2: MaxText Muon with use_all_to_all=False
    argv_no_a2a = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=maxtext_muon",
        "model_name=llama3.1-8b",
        "muon_use_all_to_all=False",
    ]
    config_no_a2a = pyconfig.initialize(argv_no_a2a)

    with (
        patch.object(optimizers, "get_maxtext_muon_weight_dimension_numbers") as mock_get_smdn,
        patch.object(optimizers, "maxtext_muon") as mock_maxtext_muon,
    ):
      mock_get_smdn.return_value = {}
      optimizers.get_optimizer(config_no_a2a, learning_rate_schedule, model=model)
      mock_get_smdn.assert_called_once_with(model, config_no_a2a, mesh=None)
      mock_maxtext_muon.assert_called_once()
      _, kwargs = mock_maxtext_muon.call_args
      self.assertEqual(kwargs["ns_steps"], 5)
      self.assertEqual(kwargs["ns_coeffs"], (3.4445, -4.7750, 2.0315))
      self.assertEqual(kwargs["muon_weight_dimension_numbers"], mock_get_smdn.return_value)
      self.assertFalse(kwargs["use_all_to_all"])

    # Case 3: Default Muon Type (defaults to optax_muon)
    argv_default = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "model_name=llama3.1-8b",
    ]
    config_default = pyconfig.initialize(argv_default)

    with (
        patch.object(optimizers, "get_muon_weight_dimension_numbers") as mock_get_mdn,
        patch.object(optimizers, "optax_muon") as mock_optax_muon,
    ):
      mock_get_mdn.return_value = {}
      optimizers.get_optimizer(config_default, learning_rate_schedule, model=model)
      mock_get_mdn.assert_called_once_with(model, config_default)
      mock_optax_muon.assert_called_once()
      _, kwargs = mock_optax_muon.call_args
      self.assertEqual(kwargs["ns_steps"], 5)
      self.assertEqual(kwargs["ns_coeffs"], (3.4445, -4.7750, 2.0315))
      self.assertEqual(kwargs["muon_weight_dimension_numbers"], mock_get_mdn.return_value)
      self.assertNotIn("use_all_to_all", kwargs)

    # Case 4: Explicit Optax Muon (muon_type=optax_muon)
    argv_optax = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=optax_muon",
        "model_name=llama3.1-8b",
    ]
    config_optax = pyconfig.initialize(argv_optax)

    with (
        patch.object(optimizers, "get_muon_weight_dimension_numbers") as mock_get_mdn,
        patch.object(optimizers, "optax_muon") as mock_optax_muon,
    ):
      mock_get_mdn.return_value = {}
      optimizers.get_optimizer(config_optax, learning_rate_schedule, model=model)
      mock_get_mdn.assert_called_once_with(model, config_optax)
      mock_optax_muon.assert_called_once()
      _, kwargs = mock_optax_muon.call_args
      self.assertEqual(kwargs["ns_steps"], 5)
      self.assertEqual(kwargs["ns_coeffs"], (3.4445, -4.7750, 2.0315))
      self.assertEqual(kwargs["muon_weight_dimension_numbers"], mock_get_mdn.return_value)
      self.assertNotIn("use_all_to_all", kwargs)

    # Case 5: Optax Muon with muon_use_all_to_all=True raises AssertionError
    argv_optax_a2a = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=optax_muon",
        "model_name=llama3.1-8b",
        "muon_use_all_to_all=True",
    ]
    config_optax_a2a = pyconfig.initialize(argv_optax_a2a)
    with self.assertRaises(AssertionError):
      optimizers.get_optimizer(config_optax_a2a, learning_rate_schedule, model=model)

    # Case 6: Invalid muon_type raises ValueError
    argv_invalid = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=invalid_type",
        "model_name=llama3.1-8b",
    ]
    config_invalid = pyconfig.initialize(argv_invalid)
    with self.assertRaises(ValueError):
      optimizers.get_optimizer(config_invalid, learning_rate_schedule, model=model)

  def test_maxtext_muon_wires_named_sharding_and_mesh(self):
    """Verifies that get_optimizer forwards mesh and propagates ShardedMuonDimensionNumbers with NamedSharding."""
    devices = np.array(jax.devices()[:1]).reshape((1, 1))
    mesh = jax.sharding.Mesh(devices, ("data", "model"))
    sharded_dim_nums = {
        "params": {
            "mlp": {
                "kernel": smdn(
                    reduction_axis=(0,),
                    output_axis=(-1,),
                    sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model")),
                )
            }
        }
    }
    model = MagicMock()
    learning_rate_schedule = MagicMock()
    argv = [
        "",
        get_test_config_path(),
        "run_name=test",
        "opt_type=muon",
        "muon_type=maxtext_muon",
        "model_name=llama3.1-8b",
    ]
    config = pyconfig.initialize(argv)

    with (
        patch.object(
            optimizers, "get_maxtext_muon_weight_dimension_numbers", return_value=sharded_dim_nums
        ) as mock_get_smdn,
        patch.object(optimizers, "maxtext_muon") as mock_maxtext_muon,
    ):
      optimizers.get_optimizer(config, learning_rate_schedule, model=model, mesh=mesh)
      mock_get_smdn.assert_called_once_with(model, config, mesh=mesh)
      mock_maxtext_muon.assert_called_once()
      _, kwargs = mock_maxtext_muon.call_args
      passed_dim_nums = kwargs["muon_weight_dimension_numbers"]
      self.assertEqual(passed_dim_nums, sharded_dim_nums)
      kernel_spec = passed_dim_nums["params"]["mlp"]["kernel"]
      self.assertIsInstance(kernel_spec.sharding, jax.sharding.NamedSharding)
      self.assertEqual(kernel_spec.sharding.mesh, mesh)
      self.assertEqual(kernel_spec.sharding.spec, jax.sharding.PartitionSpec("data", "model"))

  @parameterized.named_parameters(
      ("optax_muon", "optax_muon"),
      ("maxtext_muon", "maxtext_muon"),
  )
  def test_prefuse_moe_weights_muon_matches_unfused(self, muon_type):
    """Pre-fused MoE `wi = [wi_0 | wi_1]` produces identical Muon updates to separate `wi_0, wi_1`."""

    class UnfusedMoeModel(nnx.Module):

      def __init__(self, w0, w1, wo, gate_k, scale):
        self.MoeBlock_0 = nnx.Module()  # pylint: disable=invalid-name
        self.MoeBlock_0.wi_0 = nnx.Param(w0)
        self.MoeBlock_0.wi_1 = nnx.Param(w1)
        self.MoeBlock_0.wo = nnx.Param(wo)
        self.MoeBlock_0.gate = nnx.Module()
        self.MoeBlock_0.gate.kernel = nnx.Param(gate_k)
        self.scale = nnx.Param(scale)

    class PrefusedMoeModel(nnx.Module):

      def __init__(self, w0, w1, wo, gate_k, scale):
        self.MoeBlock_0 = nnx.Module()  # pylint: disable=invalid-name
        self.MoeBlock_0.wi = nnx.Param(jnp.concatenate([w0, w1], axis=-1))
        self.MoeBlock_0.wo = nnx.Param(wo)
        self.MoeBlock_0.gate = nnx.Module()
        self.MoeBlock_0.gate.kernel = nnx.Param(gate_k)
        self.scale = nnx.Param(scale)

    keys = jax.random.split(jax.random.key(41), 10)
    w0 = jax.random.normal(keys[0], (4, 8, 6), dtype=jnp.float32)
    w1 = jax.random.normal(keys[1], (4, 8, 6), dtype=jnp.float32)
    wo = jax.random.normal(keys[2], (4, 6, 8), dtype=jnp.float32)
    gate_k = jax.random.normal(keys[3], (8, 4), dtype=jnp.float32)
    scale = jnp.ones((8,), dtype=jnp.float32)

    model_unfused = UnfusedMoeModel(w0, w1, wo, gate_k, scale)
    model_prefused = PrefusedMoeModel(w0, w1, wo, gate_k, scale)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1, 1)), ("data", "model"))

    base_args = [
        "",
        get_test_config_path(),
        "run_name=test_prefuse_muon",
        "opt_type=muon",
        f"muon_type={muon_type}",
        "muon_consistent_rms=0.2",
        "adam_weight_decay=0.1",
    ]
    cfg_unfused = pyconfig.initialize(base_args + ["prefuse_moe_weights=False"])
    cfg_prefused = pyconfig.initialize(base_args + ["prefuse_moe_weights=True"])

    tx_unfused = optimizers.get_optimizer(cfg_unfused, lambda _: 1e-2, model=model_unfused, mesh=mesh)
    tx_prefused = optimizers.get_optimizer(cfg_prefused, lambda _: 1e-2, model=model_prefused, mesh=mesh)
    nnx_opt_unfused = nnx.Optimizer(model_unfused, tx_unfused, wrt=nnx.Param)
    nnx_opt_prefused = nnx.Optimizer(model_prefused, tx_prefused, wrt=nnx.Param)

    # Verify optimizer state stores pre-fused `wi` momentum as a single (4, 8, 12) leaf.
    prefused_state_leaves = [
        x.shape for x in jax.tree.leaves(nnx.as_pure(nnx.state(nnx_opt_prefused))) if hasattr(x, "shape")
    ]
    self.assertIn((4, 8, 12), prefused_state_leaves)
    self.assertNotIn((4, 8, 6), prefused_state_leaves)

    g_w0 = jax.random.normal(keys[4], w0.shape, dtype=jnp.float32)
    g_w1 = jax.random.normal(keys[5], w1.shape, dtype=jnp.float32)
    g_wo = jax.random.normal(keys[6], wo.shape, dtype=jnp.float32)
    g_gate = jax.random.normal(keys[7], gate_k.shape, dtype=jnp.float32)
    g_scale = jax.random.normal(keys[8], scale.shape, dtype=jnp.float32)

    grads_unfused = nnx.clone(nnx.state(model_unfused, nnx.Param))
    grads_unfused["MoeBlock_0"]["wi_0"].set_value(g_w0)
    grads_unfused["MoeBlock_0"]["wi_1"].set_value(g_w1)
    grads_unfused["MoeBlock_0"]["wo"].set_value(g_wo)
    grads_unfused["MoeBlock_0"]["gate"]["kernel"].set_value(g_gate)
    grads_unfused["scale"].set_value(g_scale)

    grads_prefused = nnx.clone(nnx.state(model_prefused, nnx.Param))
    grads_prefused["MoeBlock_0"]["wi"].set_value(jnp.concatenate([g_w0, g_w1], axis=-1))
    grads_prefused["MoeBlock_0"]["wo"].set_value(g_wo)
    grads_prefused["MoeBlock_0"]["gate"]["kernel"].set_value(g_gate)
    grads_prefused["scale"].set_value(g_scale)

    nnx_opt_unfused.update(model_unfused, grads_unfused)
    nnx_opt_prefused.update(model_prefused, grads_prefused)

    expected_wi = jnp.concatenate(
        [model_unfused.MoeBlock_0.wi_0.get_value(), model_unfused.MoeBlock_0.wi_1.get_value()],
        axis=-1,
    )
    np.testing.assert_allclose(model_prefused.MoeBlock_0.wi.get_value(), expected_wi, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        model_prefused.MoeBlock_0.wo.get_value(),
        model_unfused.MoeBlock_0.wo.get_value(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        model_prefused.scale.get_value(),
        model_unfused.scale.get_value(),
        rtol=1e-6,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      ("optax_muon", "optax_muon"),
      ("maxtext_muon", "maxtext_muon"),
  )
  def test_per_head_muon_matches_separate_heads(self, muon_type):
    """Kimi-K3 Per-Head Muon matches explicit per-head KDA Q/K/V, MLA wq_b/wkv_b, and AdamW AttnRes."""
    num_heads, head_dim, emb_dim, kv_lora, q_lora = 4, 6, 16, 8, 10

    class FusedKimiAttnModel(nnx.Module):
      """Kimi-K3-like NNX module with flat KDA Q, MLA wq_b/wkv_b, and AttnRes proj."""

      def __init__(self, q_heads, wq_b, wk_b, wv_b, res_proj):
        self.layers_0 = nnx.Module()
        self.layers_0.self_attention = nnx.Module()
        self.layers_0.self_attention.q_proj = nnx.Module()
        # Flat [emb_dim, num_heads * head_dim]
        self.layers_0.self_attention.q_proj.kernel = nnx.Param(q_heads.reshape(emb_dim, num_heads * head_dim))
        self.layers_0.self_attention_res_proj = nnx.Module()
        self.layers_0.self_attention_res_proj.kernel = nnx.Param(res_proj)

        self.layers_3 = nnx.Module()
        self.layers_3.self_attention = nnx.Module()
        self.layers_3.self_attention.wq_b = nnx.Module()
        self.layers_3.self_attention.wq_b.kernel = nnx.Param(wq_b)
        self.layers_3.self_attention.wkv_b = nnx.Module()
        self.layers_3.self_attention.wkv_b.kernel = nnx.Param(jnp.concatenate([wk_b, wv_b], axis=-1))

    class SplitRefModel(nnx.Module):
      """Reference model with explicitly separated per-head 2D matrices."""

      def __init__(self, q_heads, wq_b, wk_b, wv_b, res_proj):
        # Independent 2D matrices per head so default Muon orthogonalizes each head independently.
        for h in range(num_heads):
          setattr(self, f"q_h{h}", nnx.Param(q_heads[:, h, :]))
          setattr(self, f"wqb_h{h}", nnx.Param(wq_b[:, h, :]))
          setattr(self, f"wkb_h{h}", nnx.Param(wk_b[:, h, :]))
          setattr(self, f"wvb_h{h}", nnx.Param(wv_b[:, h, :]))
        # 1D vector so AdamW runs on it identically to excluded [emb_dim, 1] res_proj.
        self.res_proj_1d = nnx.Param(res_proj[:, 0])

    keys = jax.random.split(jax.random.key(55), 10)
    q_heads = jax.random.normal(keys[0], (emb_dim, num_heads, head_dim), dtype=jnp.float32)
    wq_b = jax.random.normal(keys[1], (q_lora, num_heads, head_dim + 4), dtype=jnp.float32)
    wk_b = jax.random.normal(keys[2], (kv_lora, num_heads, head_dim), dtype=jnp.float32)
    wv_b = jax.random.normal(keys[3], (kv_lora, num_heads, head_dim), dtype=jnp.float32)
    res_proj = jax.random.normal(keys[4], (emb_dim, 1), dtype=jnp.float32)

    g_q_heads = jax.random.normal(keys[5], q_heads.shape, dtype=jnp.float32)
    g_wq_b = jax.random.normal(keys[6], wq_b.shape, dtype=jnp.float32)
    g_wk_b = jax.random.normal(keys[7], wk_b.shape, dtype=jnp.float32)
    g_wv_b = jax.random.normal(keys[8], wv_b.shape, dtype=jnp.float32)
    g_res_proj = jax.random.normal(keys[9], res_proj.shape, dtype=jnp.float32)

    model_kimi = FusedKimiAttnModel(q_heads, wq_b, wk_b, wv_b, res_proj)
    model_ref = SplitRefModel(q_heads, wq_b, wk_b, wv_b, res_proj)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1, 1)), ("data", "model"))

    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "run_name=test_per_head_muon",
            "decoder_block=kimi_linear",
            "packing=False",
            "opt_type=muon",
            f"muon_type={muon_type}",
            "muon_per_head_qkv=True",
            "muon_consistent_rms=0.2",
            "muon_weight_decay=0.1",
            "adam_weight_decay=0.1",
            f"base_num_query_heads={num_heads}",
            f"base_num_kv_heads={num_heads}",
            f"qk_nope_head_dim={head_dim}",
            f"v_head_dim={head_dim}",
        ]
    )
    tx_kimi = optimizers.get_optimizer(cfg, lambda _: 1e-2, model=model_kimi, mesh=mesh)
    tx_ref = optimizers.get_optimizer(cfg, lambda _: 1e-2, model=model_ref, mesh=mesh)
    opt_kimi = nnx.Optimizer(model_kimi, tx_kimi, wrt=nnx.Param)
    opt_ref = nnx.Optimizer(model_ref, tx_ref, wrt=nnx.Param)

    # Verify optimizer state keeps original unsplit shapes.
    kimi_state_shapes = [x.shape for x in jax.tree.leaves(nnx.as_pure(nnx.state(opt_kimi))) if hasattr(x, "shape")]
    self.assertIn((emb_dim, num_heads * head_dim), kimi_state_shapes)
    self.assertIn((kv_lora, num_heads, 2 * head_dim), kimi_state_shapes)

    grads_kimi = nnx.clone(nnx.state(model_kimi, nnx.Param))
    grads_kimi["layers_0"]["self_attention"]["q_proj"]["kernel"].set_value(
        g_q_heads.reshape(emb_dim, num_heads * head_dim)
    )
    grads_kimi["layers_0"]["self_attention_res_proj"]["kernel"].set_value(g_res_proj)
    grads_kimi["layers_3"]["self_attention"]["wq_b"]["kernel"].set_value(g_wq_b)
    grads_kimi["layers_3"]["self_attention"]["wkv_b"]["kernel"].set_value(jnp.concatenate([g_wk_b, g_wv_b], axis=-1))

    grads_ref = nnx.clone(nnx.state(model_ref, nnx.Param))
    for h in range(num_heads):
      grads_ref[f"q_h{h}"].set_value(g_q_heads[:, h, :])
      grads_ref[f"wqb_h{h}"].set_value(g_wq_b[:, h, :])
      grads_ref[f"wkb_h{h}"].set_value(g_wk_b[:, h, :])
      grads_ref[f"wvb_h{h}"].set_value(g_wv_b[:, h, :])
    grads_ref["res_proj_1d"].set_value(g_res_proj[:, 0])

    opt_kimi.update(model_kimi, grads_kimi)
    opt_ref.update(model_ref, grads_ref)

    expected_q = jnp.stack([getattr(model_ref, f"q_h{h}").get_value() for h in range(num_heads)], axis=1).reshape(
        emb_dim, num_heads * head_dim
    )
    expected_wqb = jnp.stack([getattr(model_ref, f"wqb_h{h}").get_value() for h in range(num_heads)], axis=1)
    expected_wkb = jnp.stack([getattr(model_ref, f"wkb_h{h}").get_value() for h in range(num_heads)], axis=1)
    expected_wvb = jnp.stack([getattr(model_ref, f"wvb_h{h}").get_value() for h in range(num_heads)], axis=1)
    expected_wkvb = jnp.concatenate([expected_wkb, expected_wvb], axis=-1)

    np.testing.assert_allclose(
        model_kimi.layers_0.self_attention.q_proj.kernel.get_value(), expected_q, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        model_kimi.layers_3.self_attention.wq_b.kernel.get_value(), expected_wqb, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        model_kimi.layers_3.self_attention.wkv_b.kernel.get_value(), expected_wkvb, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        model_kimi.layers_0.self_attention_res_proj.kernel.get_value()[:, 0],
        model_ref.res_proj_1d.get_value(),
        rtol=1e-6,
        atol=1e-6,
    )

  def test_kimi_k3_muon_config_validation(self):
    """Kimi-K3 accepts opt_type=muon with muon_per_head_qkv toggling freely and rejects unsafe combinations."""
    # Model YAML must not lock muon_per_head_qkv so CLI callers can toggle it without override_model_config=True.
    for per_head in ("True", "False"):
      cfg_cli = pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "model_name=kimi-k3",
              "opt_type=muon",
              "muon_type=maxtext_muon",
              f"muon_per_head_qkv={per_head}",
              "skip_jax_distributed_system=True",
          ]
      )
      self.assertEqual(cfg_cli.muon_per_head_qkv, per_head == "True")

    base_args = [
        "",
        get_test_config_path(),
        "model_name=kimi-k3",
        "override_model_config=True",
        "attention=dot_product",
        "opt_type=muon",
        "muon_type=maxtext_muon",
        "muon_per_head_qkv=True",
        "skip_jax_distributed_system=True",
    ]
    cfg = pyconfig.initialize(base_args)
    self.assertTrue(cfg.muon_per_head_qkv)

    with self.assertRaisesRegex(ValueError, "moe_flat_fsdp_weights"):
      pyconfig.initialize(base_args + ["moe_flat_fsdp_weights=True"])
    with self.assertRaisesRegex(ValueError, "prefetch_fsdp_weights"):
      pyconfig.initialize(base_args + ["use_qk_clip=True", "prefetch_fsdp_weights=True", "remat_policy=full"])
    with self.assertRaisesRegex(ValueError, "qk_nope_head_dim == v_head_dim"):
      pyconfig.initialize(base_args + ["qk_nope_head_dim=32", "v_head_dim=16"])

  @parameterized.parameters(8, 2)
  def test_split_and_merge_output_tree_explicit_sharding(self, num_chunks):
    """_split_output_tree and _merge_output_tree handle AxisType.Explicit for both divisible and non-divisible k."""
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires at least 4 devices for Explicit-sharding split/merge test.")

    mesh = jax.sharding.Mesh(
        np.array(devices[:4]).reshape((1, 4)),
        axis_names=("fsdp", "tensor"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "tensor"))
    arr = jax.device_put(jax.random.normal(jax.random.key(0), (16, 16), dtype=jnp.float32), sharding)
    tree = {"q_proj": arr}
    specs = {"q_proj": (-1, num_chunks)}

    def roundtrip(t):
      targets = optimizers._extract_explicit_sharding_tree(specs, t)  # pylint: disable=protected-access
      split = optimizers._split_output_tree(specs, t)  # pylint: disable=protected-access
      merged = optimizers._merge_output_tree(specs, split, target_shardings=targets)  # pylint: disable=protected-access
      # Also verify restoring Explicit sharding across a different wrapper container (VariableState vs bare array).
      wrapped_targets = optimizers._extract_explicit_sharding_tree(  # pylint: disable=protected-access
          specs, {"q_proj": nnx.VariableState(type=nnx.Param, value=t["q_proj"])}
      )
      merged_from_wrapped = optimizers._merge_output_tree(  # pylint: disable=protected-access
          specs, split, target_shardings=wrapped_targets
      )
      return split, merged, merged_from_wrapped

    with jax.set_mesh(mesh):
      split_t, merged_t, merged_wrapped_t = jax.jit(roundtrip)(tree)
      bad_targets = {"q_proj": optimizers._SplitLeafShardings((sharding, sharding))}  # pylint: disable=protected-access
      with self.assertRaisesRegex(ValueError, "Target sharding structure mismatch"):
        optimizers._merge_output_tree(specs, split_t, target_shardings=bad_targets)  # pylint: disable=protected-access

    self.assertEqual(split_t["q_proj"].shape, (16, num_chunks, 16 // num_chunks))
    self.assertEqual(merged_t["q_proj"].shape, (16, 16))
    self.assertEqual(merged_t["q_proj"].sharding, sharding)
    self.assertEqual(merged_wrapped_t["q_proj"].sharding, sharding)
    np.testing.assert_allclose(np.asarray(jax.device_get(merged_t["q_proj"])), np.asarray(jax.device_get(arr)))
    np.testing.assert_allclose(np.asarray(jax.device_get(merged_wrapped_t["q_proj"])), np.asarray(jax.device_get(arr)))


if __name__ == "__main__":
  absltest.main()
