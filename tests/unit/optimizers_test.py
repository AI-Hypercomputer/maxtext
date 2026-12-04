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

import re
from typing import NamedTuple
from unittest.mock import MagicMock, patch

from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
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
  )
  def test_optimizer_without_mask(self, opt_type, mock_target, mock_attr):
    """Test that optimizer receives None for mask when config is empty"""
    argv = ["", get_test_config_path(), "run_name=test", f"opt_type={opt_type}"]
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
          ("vision_encoder", encoders.VisionEncoder, "Qwen3OmniMoeVisionEncoder_0", "freeze_vision_encoder_params"),
          ("audio_encoder", encoders.AudioEncoder, "Qwen3OmniAudioEncoder_0", "freeze_audio_encoder_params"),
      ),
      freeze=(True, False),
  )
  def test_flag_makes_only_the_tower_of_a_real_encoder_untrainable(self, encoder, freeze):
    name, encoder_cls, tower_name, flag = encoder
    argv = ["", get_test_config_path(), "run_name=test_freeze_real_encoder", "model_name=qwen3-omni-30b-a3b"]
    config = pyconfig.initialize(argv + [f"{flag}={freeze}"])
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


if __name__ == "__main__":
  absltest.main()
