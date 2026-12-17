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

"""Unit and PyTorch numerical parity tests for Pi0.5 (PI05) in MaxText-M3."""

import os
import unittest

import pytest

pytest.importorskip("diffusers")  # M3 diffusion pipelines and sample.py require diffusers.

# pylint: disable=wrong-import-position
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSERS_PARAM_MAPPING, PI05_HF_TO_MAXTEXT
from maxtext.checkpoint_conversion.utils.utils import validate_and_filter_param_map_keys
from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines.pi05_pipeline import Pi05Pipeline
from maxtext.m3.models.pi05 import PI05ForConditionalGeneration

# pylint: enable=wrong-import-position

try:
  import torch
  import transformers
except ImportError:
  torch = None
  transformers = None

_PI05_YML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "src",
    "maxtext",
    "m3",
    "models",
    "pi05",
    "configs",
    "pi05-base.yml",
)

_TINY_CONFIG = {
    "vlm_config": {
        "model_type": "paligemma",
        "text_config": {
            "model_type": "gemma",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "vocab_size": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        },
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": 32,
            "intermediate_size": 64,
            "patch_size": 14,
            "image_size": 28,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_channels": 3,
            "layer_norm_eps": 1e-6,
            "vocab_size": 256,
            "vision_use_head": False,
        },
        "projection_dim": 64,
        "image_token_id": 255,
    },
    "dit_config": {
        "model_type": "gemma",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    },
    "chunk_size": 4,
    "max_action_dim": 8,
    "num_inference_steps": 4,
    "min_period": 4e-3,
    "max_period": 4.0,
}


def _abstract_shapes(model_kwargs):
  """Returns `{flat maxtext key: shape}` for an abstract `PI05ForConditionalGeneration`."""
  model = nnx.eval_shape(lambda: PI05ForConditionalGeneration(**model_kwargs, rngs=nnx.Rngs(0)))
  params = nnx.state(model, nnx.Param).to_pure_dict()
  return {"-".join(map(str, path)): tuple(leaf.shape) for path, leaf in flatten_dict(params).items()}


def _convert_state_dict(hf_state_dict, hf_config, key_style="transformers"):
  """Converts a PyTorch HF state_dict into a nested MaxText param dict using `PI05_HF_TO_MAXTEXT`."""
  mapping = PI05_HF_TO_MAXTEXT.param_mapping("transformer", hf_config, scan_layers=False, key_style=key_style)
  hooks = PI05_HF_TO_MAXTEXT.hook_fns("transformer", hf_config, scan_layers=False, key_style=key_style)
  state = {}
  for mt_key, hf_key in mapping.items():
    weight = hf_state_dict[hf_key].detach().cpu().numpy()
    hook = hooks.get(mt_key)
    if hook is not None:
      weight = hook(weight, None)
    *parents, leaf = mt_key.split("-")
    node = state
    for part in parents:
      node = node.setdefault(part, {})
    node[leaf] = np.array(weight, dtype=np.float32, copy=True)
  return state


def _load_into_nnx(model, state_dict_tree):
  """Loads a nested param dict into an NNX `PI05ForConditionalGeneration` instance."""
  flat = {
      tuple(int(p) if isinstance(p, str) and p.isdigit() else p for p in path): jnp.asarray(v)
      for path, v in flatten_dict(state_dict_tree).items()
  }
  params = nnx.state(model, nnx.Param)
  nnx.replace_by_pure_dict(params, unflatten_dict(flat))
  nnx.update(model, params)


def _build_randomized_hf_pi05():
  """Creates a tiny HF `PI05ForConditionalGeneration` with randomized norm and adaRMSNorm weights."""
  torch.manual_seed(42)
  hf_cfg = transformers.PI05Config.from_dict(_TINY_CONFIG)
  hf_model = transformers.PI05ForConditionalGeneration(hf_cfg).eval()
  with torch.no_grad():
    for name, param in hf_model.named_parameters():
      # Randomize zero-initialized RMSNorm / adaRMSNorm dense weights so every path is tested.
      if "layernorm" in name or ".norm." in name:
        param.copy_(0.1 * torch.randn_like(param))
  return hf_model, hf_cfg


def _make_sample_inputs(with_attention_mask=True):
  """Builds deterministic multi-camera inputs for Pi0.5 parity tests."""
  rng = np.random.default_rng(7)
  # 2 cameras, 28/14 = 2x2 = 4 image tokens per camera.
  # Sample 0 uses 2 cameras (8 image tokens + 3 text tokens + 1 pad = 12).
  # Sample 1 uses 1 camera (4 image tokens + 5 text tokens + 3 pad = 12).
  input_ids = np.array(
      [
          [255, 255, 255, 255, 255, 255, 255, 255, 10, 20, 30, 0],
          [255, 255, 255, 255, 5, 6, 7, 8, 9, 0, 0, 0],
      ],
      dtype=np.int64,
  )
  pixel_values = rng.standard_normal((2, 2, 3, 28, 28)).astype(np.float32)
  pixel_attention_mask = np.array([[True, True], [True, False]], dtype=np.bool_)
  attention_mask = (
      np.array(
          [
              [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
              [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
          ],
          dtype=np.int64,
      )
      if with_attention_mask
      else None
  )
  noise = rng.standard_normal((2, _TINY_CONFIG["chunk_size"], _TINY_CONFIG["max_action_dim"])).astype(np.float32)
  timestep = np.array([0.75, 0.25], dtype=np.float32)
  return input_ids, pixel_values, pixel_attention_mask, attention_mask, noise, timestep


class Pi05MappingAndConfigTest(parameterized.TestCase):

  def test_registered(self):
    self.assertIs(DIFFUSERS_PARAM_MAPPING["pi05"], PI05_HF_TO_MAXTEXT)
    self.assertEqual(set(PI05_HF_TO_MAXTEXT.COMPONENTS), {"transformer"})

  @parameterized.named_parameters(
      ("tiny_transformers", _TINY_CONFIG, "transformers", 91),
      ("tiny_lerobot", _TINY_CONFIG, "lerobot", 91),
      ("full_transformers", {}, "transformers", 811),
      ("full_lerobot", {"type": "pi05"}, "auto", 811),
  )
  def test_mapping_covers_model(self, cfg, key_style, expected_count):
    model_kwargs = {k: v for k, v in cfg.items() if k != "type"}
    target = _abstract_shapes(model_kwargs)
    mapping = PI05_HF_TO_MAXTEXT.param_mapping("transformer", cfg, scan_layers=False, key_style=key_style)
    hooks = PI05_HF_TO_MAXTEXT.hook_fns("transformer", cfg, scan_layers=False, key_style=key_style)
    keys = validate_and_filter_param_map_keys(mapping.keys(), set(target))
    self.assertLen(keys, expected_count)
    self.assertLen(keys, len(target))
    hf_keys = list(mapping.values())
    self.assertLen(set(hf_keys), len(hf_keys), "Duplicate HF key in PI05_HF_TO_MAXTEXT")
    for key in keys:
      hook = hooks.get(key)
      shape = target[key]
      if hook is None:
        in_shape = shape
      elif hook.__name__ == "transpose":
        in_shape = shape[::-1]
      elif hook.__name__ == "conv":
        in_shape = (shape[-1], shape[-2], shape[0], shape[1])
      else:
        raise AssertionError(f"Unexpected hook {hook.__name__}")
      out = hook(np.zeros(in_shape, np.float32), shape) if hook else np.zeros(in_shape, np.float32)
      self.assertEqual(out.shape, shape, key)

  def test_param_dtype(self):
    dtype = PI05_HF_TO_MAXTEXT.param_dtype
    self.assertEqual(dtype("transformer", "model-dit-layers-0-self_attn-q_proj-kernel", "bfloat16"), np.dtype("bfloat16"))
    for key in (
        "model-dit-layers-0-input_layernorm-dense-kernel",
        "model-vlm-language_model-norm-weight",
        "embed_action_time-action_in_proj-kernel",
        "action_out_proj-kernel",
    ):
      self.assertEqual(dtype("transformer", key, "bfloat16"), np.dtype(np.float32), key)

  def test_yaml_and_pipeline_registration(self):
    cfg = config_lib.initialize(["prog", _PI05_YML, "run_name=pi05_test"], unittest=True)
    self.assertEqual(cfg.pipeline.model_name, "pi05")
    self.assertEqual(cfg.pipeline.model_type, "VLA")
    self.assertEqual(cfg.pipeline.pipeline_class, "maxtext.m3.diffuser_pipelines.pi05_pipeline.Pi05Pipeline")
    self.assertEqual(list(cfg.pipeline.supported_types), ["VLA"])
    self.assertIs(sample.get_pipeline_class(cfg.pipeline), Pi05Pipeline)

    bad_cfg = config_lib.initialize(["prog", _PI05_YML, "run_name=pi05_test", "pipeline.model_type=T2V"], unittest=True)
    with self.assertRaises(NotImplementedError):
      sample.get_pipeline_class(bad_cfg.pipeline)


@unittest.skipIf(torch is None or transformers is None, "requires torch and transformers")
class Pi05PyTorchParityTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("with_attention_mask", True),
      ("without_attention_mask", False),
  )
  def test_single_step_velocity_parity(self, with_attention_mask):
    hf_model, hf_cfg = _build_randomized_hf_pi05()
    converted = _convert_state_dict(hf_model.state_dict(), hf_cfg, key_style="transformers")

    nnx_model = PI05ForConditionalGeneration(
        vlm_config=_TINY_CONFIG["vlm_config"],
        dit_config=_TINY_CONFIG["dit_config"],
        chunk_size=_TINY_CONFIG["chunk_size"],
        max_action_dim=_TINY_CONFIG["max_action_dim"],
        num_inference_steps=_TINY_CONFIG["num_inference_steps"],
        min_period=_TINY_CONFIG["min_period"],
        max_period=_TINY_CONFIG["max_period"],
        dtype=jnp.float32,
        param_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    _load_into_nnx(nnx_model, converted)

    input_ids, pixel_values, pixel_attention_mask, attention_mask, noise, timestep = _make_sample_inputs(
        with_attention_mask=with_attention_mask
    )

    with torch.no_grad():
      pt_out = hf_model(
          input_ids=torch.from_numpy(input_ids),
          pixel_values=torch.from_numpy(pixel_values),
          pixel_attention_mask=torch.from_numpy(pixel_attention_mask),
          attention_mask=torch.from_numpy(attention_mask) if attention_mask is not None else None,
          noise=torch.from_numpy(noise),
          timestep=torch.from_numpy(timestep),
      ).logits.numpy()

    with jax.default_matmul_precision("float32"):
      jax_out, _ = nnx_model(
          input_ids=jnp.asarray(input_ids),
          pixel_values=jnp.asarray(pixel_values),
          noise=jnp.asarray(noise),
          timestep=jnp.asarray(timestep),
          pixel_attention_mask=jnp.asarray(pixel_attention_mask),
          attention_mask=jnp.asarray(attention_mask) if attention_mask is not None else None,
      )
    jax_out_np = np.asarray(jax_out)
    self.assertEqual(jax_out_np.shape, pt_out.shape)
    np.testing.assert_allclose(jax_out_np, pt_out, atol=1e-4, rtol=1e-4)

  def test_multi_step_sample_actions_and_pipeline_parity(self):
    hf_model, hf_cfg = _build_randomized_hf_pi05()
    converted = _convert_state_dict(hf_model.state_dict(), hf_cfg, key_style="transformers")

    nnx_cfg = {
        "vlm_config": _TINY_CONFIG["vlm_config"],
        "dit_config": _TINY_CONFIG["dit_config"],
        "chunk_size": _TINY_CONFIG["chunk_size"],
        "max_action_dim": _TINY_CONFIG["max_action_dim"],
        "num_inference_steps": _TINY_CONFIG["num_inference_steps"],
        "min_period": _TINY_CONFIG["min_period"],
        "max_period": _TINY_CONFIG["max_period"],
    }
    cfg = config_lib.initialize(
        [
            "prog",
            _PI05_YML,
            "run_name=pi05_parity",
            "transformer.weights_dtype=float32",
            "transformer.activations_dtype=float32",
        ],
        unittest=True,
    )
    pipeline = Pi05Pipeline.from_checkpoint(
        cfg,
        restored_checkpoint={"transformer_state": converted, "transformer_config": nnx_cfg},
    )

    input_ids, pixel_values, pixel_attention_mask, attention_mask, noise, _ = _make_sample_inputs(
        with_attention_mask=True
    )

    with torch.no_grad():
      pt_actions = hf_model.sample_actions(
          input_ids=torch.from_numpy(input_ids),
          pixel_values=torch.from_numpy(pixel_values),
          pixel_attention_mask=torch.from_numpy(pixel_attention_mask),
          attention_mask=torch.from_numpy(attention_mask),
          noise=torch.from_numpy(noise.copy()),
          num_steps=4,
      ).numpy()

    with jax.default_matmul_precision("float32"):
      jax_actions = np.asarray(
          pipeline(
              input_ids=jnp.asarray(input_ids),
              pixel_values=jnp.asarray(pixel_values),
              pixel_attention_mask=jnp.asarray(pixel_attention_mask),
              attention_mask=jnp.asarray(attention_mask),
              noise=jnp.asarray(noise.copy()),
              num_inference_steps=4,
          )
      )

    self.assertEqual(jax_actions.shape, pt_actions.shape)
    np.testing.assert_allclose(jax_actions, pt_actions, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
  absltest.main()
