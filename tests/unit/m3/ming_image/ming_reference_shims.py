# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test helpers: import the Ming-Image-Ant PyTorch reference (written for transformers 4.57) under newer transformers.

The reference repo is `MING_IMAGE_REPO` (default `~/workspace/diffusion/ming/Ming-Image-Ant`). `import_reference()`
installs small compatibility shims (symbols removed in transformers 5) and returns the reference modules, or None when
the repo / torch / transformers are unavailable. Also loads NNX models from HF-keyed state dicts through the
`*_param_mapping` functions exactly like `to_maxtext_diffusers.convert_diffusers_component`.
"""

import importlib
import os
import sys

from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax.numpy as jnp
import numpy as np

REPO = os.environ.get("MING_IMAGE_REPO", os.path.expanduser("~/workspace/diffusion/ming/Ming-Image-Ant"))


def _default_rope_init(config, device=None, seq_len=None):  # pylint: disable=unused-argument
  """transformers 4.57 `_compute_default_rope_parameters` (removed from ROPE_INIT_FUNCTIONS in transformers 5)."""
  import torch  # pylint: disable=import-outside-toplevel

  base = getattr(config, "rope_theta", None)
  if base is None:  # transformers 5 configs keep it in `rope_parameters`.
    base = config.rope_parameters["rope_theta"]
  partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
  head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
  dim = int(head_dim * partial_rotary_factor)
  inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
  return inv_freq, 1.0


def _install_shims():
  """Restores transformers-4.x symbols the reference imports."""
  import transformers  # pylint: disable=import-outside-toplevel
  from transformers import modeling_rope_utils, pytorch_utils  # pylint: disable=import-outside-toplevel
  from transformers.utils import import_utils  # pylint: disable=import-outside-toplevel

  if not hasattr(import_utils, "is_torch_fx_available"):
    import_utils.is_torch_fx_available = lambda: False
  for name, value in (("ALL_LAYERNORM_LAYERS", []), ("is_torch_greater_or_equal_than_1_13", True)):
    if not hasattr(pytorch_utils, name):
      setattr(pytorch_utils, name, value)
  if not hasattr(transformers.utils, "is_flash_attn_greater_or_equal_2_10"):
    transformers.utils.is_flash_attn_greater_or_equal_2_10 = lambda: False
  if "default" not in modeling_rope_utils.ROPE_INIT_FUNCTIONS:
    modeling_rope_utils.ROPE_INIT_FUNCTIONS["default"] = _default_rope_init
  if REPO not in sys.path:
    sys.path.insert(0, REPO)


def import_reference(*module_names):
  """The reference modules (e.g. "modeling_bailing_moe_v2"), or None if unavailable."""
  if not os.path.isdir(REPO):
    return None
  try:
    import torch  # pylint: disable=import-outside-toplevel,unused-import
    import transformers  # pylint: disable=import-outside-toplevel,unused-import
  except ImportError:
    return None
  _install_shims()
  return tuple(importlib.import_module(name) for name in module_names)


def load_with_mapping(model, mapping_and_hooks, hf_state: dict) -> set:
  """Fills `model`'s params from `hf_state` (`{hf_key: np.ndarray}`) via a `(mapping, hooks)` pair.

  Mirrors `convert_diffusers_component`: list values are loaded one key at a time (hook with `target_shape[1:]`) and
  stacked along axis 0. Asserts that every model param is covered and shapes match. Returns the HF keys used.
  """
  mapping, hooks = mapping_and_hooks
  params = nnx.state(model, nnx.Param).to_pure_dict()
  flat = flatten_dict(params)
  used, new_flat = set(), {}
  for path, leaf in flat.items():
    key = "-".join(map(str, path))
    assert key in mapping, f"model param {key} not covered by the mapping"
    hook = hooks.get(key)
    hf_keys = mapping[key]

    def load(hf_key, target_shape, hook=hook):
      used.add(hf_key)
      weight = np.asarray(hf_state[hf_key])
      return hook(weight, target_shape) if hook is not None else weight

    if isinstance(hf_keys, list):
      value = np.stack([load(k, leaf.shape[1:]) for k in hf_keys], axis=0)
    else:
      value = load(hf_keys, leaf.shape)
    assert value.shape == tuple(leaf.shape), f"{key}: {value.shape} vs {leaf.shape}"
    new_flat[path] = jnp.asarray(value, dtype=leaf.dtype)
  nnx.update(model, unflatten_dict(new_flat))
  return used


def torch_state(module, prefix: str = "") -> dict:
  """`{prefix + name: float32 numpy}` of a torch module's state dict."""
  return {prefix + k: v.detach().float().cpu().numpy() for k, v in module.state_dict().items()}


# ------------------------------------------------------------------------------------------------------------------
# BailingMoeV3 (Ming-Image-0.1-TinyV3 text decoder) reference: `modeling_bailing_moe_v3.py` +
# `configuration_bailing_moe_v3.py` of the public `inclusionAI/Ming-3.0-audio-tiny` repo, in `MING_V3_REF_DIR`.
# Its fla GPU kernels are rebound to CPU PyTorch implementations (as in tests/unit/ming_layers_test.py).
# ------------------------------------------------------------------------------------------------------------------

V3_REF_DIR = os.environ.get("MING_V3_REF_DIR", os.path.expanduser("~/workspace/diffusion/ming_scratch/ref_v3"))


def _v3_cpu_kernels():
  """CPU replacements for fla `ShortConvolution`, `FusedRMSNormGated` and `chunk_kda` / `fused_recurrent_kda`."""
  import torch  # pylint: disable=import-outside-toplevel
  from torch import nn  # pylint: disable=import-outside-toplevel

  class TorchShortConvolution(nn.Conv1d):
    """Causal depthwise conv1d + SiLU with zero history (no cache / varlen)."""

    def __init__(self, hidden_size, kernel_size, bias=False, activation="silu", **kwargs):
      del kwargs
      super().__init__(hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=bias)
      self.activation = activation

    def forward(self, x, cache=None, output_final_state=False, cu_seqlens=None):  # pylint: disable=arguments-renamed
      assert cache is None and cu_seqlens is None, "the CPU reference supports full-sequence prefill only"
      inputs = x.transpose(1, 2)
      padded = torch.cat((inputs.new_zeros(*inputs.shape[:2], self.kernel_size[0] - 1), inputs), dim=-1)
      out = super().forward(padded).transpose(1, 2)
      if self.activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
      return out, None if not output_final_state else padded[..., -self.kernel_size[0] :]

  class TorchRMSNormGated(nn.Module):
    """`FusedRMSNormGated`: rmsnorm(x) * weight * act(g), float32 math."""

    def __init__(self, hidden_size, elementwise_affine=True, eps=1e-5, activation="swish", **kwargs):
      del kwargs
      super().__init__()
      self.eps, self.activation = eps, activation
      self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None

    def forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
      del residual, prenorm, residual_in_fp32
      xf, gf = x.float(), g.float()
      y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
      if self.weight is not None:
        y = y * self.weight.float()
      y = y * torch.sigmoid(gf) if self.activation == "sigmoid" else y * gf * torch.sigmoid(gf)
      return y.to(x.dtype)

  def torch_kda(  # pylint: disable=too-many-positional-arguments
      q,
      k,
      v,
      g,
      beta,
      A_log=None,  # pylint: disable=invalid-name
      dt_bias=None,
      initial_state=None,
      output_final_state=False,
      use_qk_l2norm_in_kernel=False,
      use_gate_in_kernel=False,
      lower_bound=None,
      cu_seqlens=None,
      scale=None,
      **kwargs,
  ):
    from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate  # pylint: disable=import-outside-toplevel
    from fla.ops.kda.naive import naive_recurrent_kda  # pylint: disable=import-outside-toplevel

    del kwargs  # safe_gate only selects a kernel variant.
    assert cu_seqlens is None, "varlen is not supported by the CPU reference"
    if use_gate_in_kernel:
      if lower_bound is not None:
        g = naive_kda_lowerbound_gate(g, A_log, dt_bias, lower_bound=lower_bound)
      else:
        g = naive_kda_gate(g, A_log, dt_bias)
    if use_qk_l2norm_in_kernel:  # fla l2norm: x / sqrt(sum(x^2) + 1e-6)
      q, k = (x.float() * torch.rsqrt(x.float().pow(2).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    return naive_recurrent_kda(
        q, k, v, g, beta, scale=scale, initial_state=initial_state, output_final_state=output_final_state
    )

  return TorchShortConvolution, TorchRMSNormGated, torch_kda


def import_reference_v3():
  """The `modeling_bailing_moe_v3` module with CPU kernels, or None when the reference / torch / fla are unavailable."""
  if not os.path.isfile(os.path.join(V3_REF_DIR, "modeling_bailing_moe_v3.py")):
    return None
  try:
    import torch  # pylint: disable=import-outside-toplevel,unused-import
    import transformers  # pylint: disable=import-outside-toplevel,unused-import
    import einops  # pylint: disable=import-outside-toplevel,unused-import
    import fla.ops.kda.naive  # pylint: disable=import-outside-toplevel,unused-import
  except ImportError:
    return None
  _install_shims()
  from transformers.dynamic_module_utils import get_class_from_dynamic_module  # pylint: disable=import-outside-toplevel

  cls = get_class_from_dynamic_module("modeling_bailing_moe_v3.BailingMoeV3ForCausalLM", V3_REF_DIR)
  mod = sys.modules[cls.__module__]
  mod.ShortConvolution, mod.FusedRMSNormGated, kda = _v3_cpu_kernels()
  mod.chunk_kda = mod.fused_recurrent_kda = kda
  return mod
