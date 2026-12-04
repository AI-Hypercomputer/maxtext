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

"""Ming-Image (inclusionAI/Ming-Image-0.1-Design) text-to-image inference pipeline.

Port of the reference `ImageGenerator.sample` / `ImageGenerationPipeline.__call__`
(github.com/inclusionAI/Ming-Image, `diffusion/{generator,pipeline}.py`) and of
`BailingMM2NativeForConditionalGeneration.get_condition_embeds_for_image_gen`:

1. Prompt -> chat template -> token ids, followed by `<image_start>` + 256 generation query tokens + `<image_end>`.
2. The MLLM (BailingMoeV2) runs once over the sequence, the query-token slots holding the learnable query embeddings.
3. `cap_feats_2` (directvlm): hidden states of layers [5, 12, 20] on the prompt tokens -> `proj_directvlm`.
   `cap_feats`: last hidden state on the query tokens -> `proj_in` -> Qwen2 connector -> `proj_out`.
4. Flow-matching Euler sampling (FlowMatchEulerDiscreteScheduler with dynamic shifting, `sigma_min = 0`) of the
   diffusion transformer; the model predicts `-velocity`. CFG only when `guidance_scale > 1` (default 1.0: off), with
   all-zero negative conditioning as the reference.
5. VAE decode (`AutoencoderKLQwenImage` == Wan VAE with 4 RGBA channels) of `latents / scaling + shift`.

Image editing (`model_type: I2I`, Ming-Image-0.1-TinyV3; reference `infer.py --task image-edit` of the Ming-Image
repo, with the BailingMoeV3VL vision path of inclusionAI/Ling-3.2-air):

* The input image (`image_path`) goes through the vision tower (`MingVisionEncoderV3`); its embeddings fill the
  `<|image_pad|>` slots of the chat prompt `[image, instruction]`, and `cap_feats_2` covers the image tokens too.
* The image, as RGBA resized (bilinear) to the closest `ASPECT_RATIO_1024` bucket in [-1, 1], is VAE-encoded (mode,
  `(z - shift) * scaling`) into reference latents that the DiT sees as a second frame at every step.
* The output has the bucket's size, resized (Lanczos) back to the input's aspect ratio as the reference does.
"""

# The jitted stage functions take graphdefs / states / arrays as flat positional args (like wan_pipeline.py).
# pylint: disable=too-many-positional-arguments

from functools import partial
import importlib
import json
import math
import os
import time
from typing import List, Optional, Union

import flax
from flax import nnx
from huggingface_hub import snapshot_download
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from PIL import Image

from maxtext.inference import aot_cache
from maxtext.m3.diffuser_pipelines.pipeline_utils import DiffusionPipeline, _restored_component, _to_int_path
from maxtext.m3.diffuser_pipelines.wan_pipeline import (
    WanPipeline,
    cast_with_exclusion,
    state_shardings,
    vae_decode_pass,
)
from maxtext.m3.models.ming_image import connector_ming
from maxtext.m3.models.ming_image import vision_encoder_ming_v3
from maxtext.m3.models.ming_image.connector_ming import MingConditioner, MingConnector
from maxtext.m3.models.ming_image.transformer_ming import MingImageTransformer
from maxtext.m3.models.wan import VAE_MESH_AXES, WAN_MESH_AXES, WanSharding
from maxtext.m3.models.wan.autoencoder_kl_wan import AutoencoderKLWanCache
from maxtext.m3.models.wan.utils_wan import create_wan_mesh, get_flash_block_sizes, get_precision
from maxtext.utils import max_logging

# model_name -> (text-encoder module under `maxtext.m3.models.ming_image`, model class). Each module provides the
# model class plus `load_tokenizer`, `format_t2i_prompt` and `build_t2i_inputs` with the same contract.
TEXT_ENCODER_MODULES = {
    "ming-image": ("text_encoder_ming", "MingTextEncoder"),  # Ming-Image-0.1-Design: BailingMoeV2
    "ming-image-tinyv3": ("text_encoder_ming_v3", "MingTextEncoderV3"),  # Ming-Image-0.1-TinyV3: BailingMoeV3VL
}

# Reference `ImageGenerationPipeline.__call__` dynamic shift (diffusers FlowMatchEulerDiscreteScheduler defaults).
_BASE_IMAGE_SEQ_LEN = 256
_MAX_IMAGE_SEQ_LEN = 4096
_BASE_SHIFT = 0.5

# Constructor arguments set by the pipeline at runtime. A stored component config can also carry them (e.g. the
# connector's HF config.json has `"dtype": "float32"`, which `model_init_config` keeps), so they are dropped from it.
_RUNTIME_KWARGS = ("dtype", "weights_dtype", "precision", "sharding", "mesh", "scan_layers", "attention")


def _architecture_config(model_config: dict) -> dict:
  return {k: v for k, v in model_config.items() if k not in _RUNTIME_KWARGS}


# Reference `process_ratio(highres=1024)` buckets `{h / w: [h, w]}` (Ming-Image `bailingmm_utils.py`): the size of the
# edit output and of the reference latents.
ASPECT_RATIO_1024 = {
    "0.25": [512, 2048], "0.26": [512, 1984], "0.27": [512, 1920], "0.28": [512, 1856],
    "0.32": [576, 1792], "0.33": [576, 1728], "0.35": [576, 1664], "0.4": [640, 1600],
    "0.42": [640, 1536], "0.48": [704, 1472], "0.5": [704, 1408], "0.52": [704, 1344],
    "0.5581": [768, 1376], "0.5625": [720, 1280], "0.5647": [768, 1360], "0.57": [768, 1344],
    "0.6": [768, 1280], "0.622": [816, 1312], "0.625": [800, 1280], "0.65": [832, 1280],
    "0.6582": [832, 1264], "0.6667": [832, 1248], "0.6709": [848, 1264], "0.68": [832, 1216],
    "0.7013": [864, 1232], "0.72": [832, 1152], "0.7467": [896, 1200], "0.75": [864, 1152],
    "0.7568": [896, 1184], "0.78": [896, 1152], "0.8": [896, 1120], "0.8056": [928, 1152],
    "0.82": [896, 1088], "0.88": [960, 1088], "0.94": [960, 1024], "0.9846": [1024, 1040],
    "1.0": [1024, 1024], "1.07": [1024, 960], "1.13": [1088, 960], "1.21": [1088, 896],
    "1.2414": [1152, 928], "1.25": [1120, 896], "1.2807": [1168, 912], "1.29": [1152, 896],
    "1.3333": [1152, 864], "1.3393": [1200, 896], "1.38": [1152, 832], "1.46": [1216, 832],
    "1.4906": [1264, 848], "1.5": [1248, 832], "1.6": [1280, 800], "1.67": [1280, 768],
    "1.75": [1344, 768], "1.7708": [1360, 768], "1.7778": [1280, 720], "2.0": [1408, 704],
    "2.09": [1472, 704], "2.4": [1536, 640], "2.5": [1600, 640], "2.89": [1664, 576],
    "3.0": [1728, 576], "3.11": [1792, 576], "3.62": [1856, 512], "3.75": [1920, 512],
    "3.88": [1984, 512], "4.0": [2048, 512],
}  # fmt: skip


def edit_sizes(height: int, width: int) -> tuple[tuple[int, int], tuple[int, int]]:
  """Reference `process_ratio(h, w, 1024)`: (bucket (H, W) closest in aspect ratio, output resize (H, W))."""
  key = min(ASPECT_RATIO_1024, key=lambda r: abs(float(r) - height / width))
  bucket_h, bucket_w = ASPECT_RATIO_1024[key]
  if bucket_h / height > bucket_w / width:
    resize = (bucket_h, int(width * bucket_h / height))
  else:
    resize = (int(height * bucket_w / width), bucket_w)
  return (bucket_h, bucket_w), resize


def reference_image_pixels(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
  """Reference `transform_reference_images` (4 channels): RGBA, bilinear resize to `size` (H, W), in [-1, 1].

  Returns `[H, W, 4]` float32 (channel-last).
  """
  image = image.convert("RGBA").resize((size[1], size[0]), Image.Resampling.BILINEAR)
  return (np.asarray(image, dtype=np.float32) / np.float32(255.0) - np.float32(0.5)) * np.float32(2.0)


def load_edit_image(path: str) -> Image.Image:
  """The edit input image; local files keep their alpha channel (the reference opens them with PIL)."""
  if os.path.isfile(path):
    with Image.open(path) as image:
      image.load()
      return image.copy()
  from diffusers.utils import load_image  # pylint: disable=import-outside-toplevel

  return load_image(path)


# Plain jits (not `aot_cache.cached_jit`, whose warmup mode returns all-zero outputs) for the edit conditioning.
@partial(jax.jit, static_argnums=(0,))
def vision_encoder_forward_pass(graphdef, state, pixel_values, pos_index, pos_weight, rope_pos):
  """Input image patches -> `[N / 4, llm hidden]` float32 LLM-space embeddings."""
  return nnx.merge(graphdef, state)(pixel_values, pos_index, pos_weight, rope_pos).astype(jnp.float32)


def vae_encode_mode(graphdef, state, rest_of_state, images):
  """`[B, T=1, H, W, 4]` images in [-1, 1] -> deterministic (mode) latents `[B, 1, h, w, z]` (jit with `graphdef` bound:
  the VAE graphdef is not hashable, so it cannot be a static argument)."""
  vae = nnx.merge(graphdef, state, rest_of_state)
  return vae.encode(images, AutoencoderKLWanCache(vae), return_dict=False)[0].mode()


def calculate_shift(image_seq_len: int) -> float:
  """`mu` of the reference pipeline: max_shift 1.35 (and max_seq = seq_len) from 4096 image tokens on, else 1.15."""
  if image_seq_len >= _MAX_IMAGE_SEQ_LEN:
    max_seq_len, max_shift = image_seq_len, 1.35
  else:
    max_seq_len, max_shift = _MAX_IMAGE_SEQ_LEN, 1.15
  m = (max_shift - _BASE_SHIFT) / (max_seq_len - _BASE_IMAGE_SEQ_LEN)
  return image_seq_len * m + (_BASE_SHIFT - m * _BASE_IMAGE_SEQ_LEN)


def flow_match_sigmas(num_inference_steps: int, image_seq_len: int) -> np.ndarray:
  """Sigmas (length `num_inference_steps + 1`, terminal 0) of the reference sampler.

  The reference sets `scheduler.sigma_min = 0` and `use_dynamic_shifting = True`, so diffusers'
  `FlowMatchEulerDiscreteScheduler.set_timesteps(mu=...)` gives `time_shift(mu, linspace(1, 0, N))` (exponential
  time shift) followed by a terminal 0.
  """
  mu = calculate_shift(image_seq_len)
  sigmas = np.linspace(1.0, 0.0, num_inference_steps, dtype=np.float64)
  with np.errstate(divide="ignore"):
    sigmas = np.where(sigmas > 0, math.exp(mu) / (math.exp(mu) + (1.0 / np.maximum(sigmas, 1e-30) - 1.0)), 0.0)
  return np.append(sigmas, 0.0).astype(np.float32)


# Plain jit (like Wan's UMT5 `text_encoder_forward_pass`), NOT `aot_cache.cached_jit`: in `aot_cache.warmup_mode()` a
# cached_jit returns all-zero outputs, which `encode_prompt` would then cache as the prompt's conditioning.
@partial(jax.jit, static_argnums=(0, 2, 4))
def text_encoder_forward_pass(
    llm_graphdef,
    llm_state,
    cond_graphdef,
    cond_state,
    conn_graphdef,
    conn_state,
    input_ids,
    position_ids,
    attention_mask,
    image_mask,
    gen_mask,
    prompt_mask,
    vision_mask=None,
    vision_embeds=None,
):
  """MLLM + conditioning head -> (cap_feats [B, Q, 2560], cap_feats_2 [B, L, 3840]) in float32.

  `vision_mask` / `vision_embeds`: an edit input image's `<|image_pad|>` slots and embeddings (None for T2I).
  """
  llm = nnx.merge(llm_graphdef, llm_state)
  conditioner = nnx.merge(cond_graphdef, cond_state)
  connector = nnx.merge(conn_graphdef, conn_state)
  vision_kwargs = {} if vision_embeds is None else {"vision_mask": vision_mask, "vision_embeds": vision_embeds}
  selected, last_hidden = llm(
      input_ids,
      position_ids,
      attention_mask,
      image_mask,
      query_embeds=conditioner.query_tokens[...],
      output_layers=tuple(conditioner.selected_hidden_states_layers),
      **vision_kwargs,
  )
  cap_feats_2 = conditioner.directvlm(jnp.concatenate(selected, axis=-1), prompt_mask)
  num_query = conditioner.query_tokens.shape[0]
  query_hidden = connector_ming.gather_gen_tokens(last_hidden, gen_mask, num_query)
  cap_feats = conditioner.learnable(query_hidden, connector)
  return cap_feats.astype(jnp.float32), cap_feats_2.astype(jnp.float32)


@partial(aot_cache.cached_jit, static_argnames=("do_cfg",))
def transformer_euler_step(
    graphdef,
    state,
    rest_of_state,
    latents,
    sigma,
    sigma_next,
    cap_feats,
    cap_mask,
    cap_feats_2,
    cap2_mask,
    guidance_scale,
    ref_latents=None,
    do_cfg: bool = False,
):
  """One Euler step `x <- x + (sigma_next - sigma) * v` with `v = -transformer(x, 1 - sigma)` (float32 latents).

  `ref_latents` ([B, h, w, C], image editing) condition both CFG halves, as the reference `ref.repeat(2)`.
  """
  transformer = nnx.merge(graphdef, state, rest_of_state)
  batch = latents.shape[0]
  timestep = jnp.full((batch,), 1.0 - sigma, dtype=jnp.float32)  # reference: (1000 - t) / 1000, t = 1000 * sigma
  model_latents = latents.astype(transformer.dtype)
  if ref_latents is not None:
    ref_latents = ref_latents.astype(transformer.dtype)
  if do_cfg:
    # Negative conditioning is all zeros (same lengths) as in the reference `ImageGenerator.sample`.
    out = transformer(
        jnp.concatenate([model_latents, model_latents], axis=0),
        jnp.concatenate([timestep, timestep], axis=0),
        jnp.concatenate([cap_feats, jnp.zeros_like(cap_feats)], axis=0),
        jnp.concatenate([cap_mask, cap_mask], axis=0),
        jnp.concatenate([cap_feats_2, jnp.zeros_like(cap_feats_2)], axis=0),
        jnp.concatenate([cap2_mask, cap2_mask], axis=0),
        None if ref_latents is None else jnp.concatenate([ref_latents, ref_latents], axis=0),
    ).astype(jnp.float32)
    pos, neg = out[:batch], out[batch:]
    out = pos + guidance_scale * (pos - neg)  # reference formula (not neg + s * (pos - neg))
  else:
    out = transformer(model_latents, timestep, cap_feats, cap_mask, cap_feats_2, cap2_mask, ref_latents)
    out = out.astype(jnp.float32)
  return latents + (sigma_next - sigma) * (-out)


def _place_params(model_factory, params, mesh: Mesh, dtype, rngs: nnx.Rngs, name: str):
  """eval_shape `model_factory`, then device_put the (string-keyed) checkpoint `params` with the model's shardings."""
  model = nnx.eval_shape(model_factory, rngs=rngs)
  graphdef, state, rest_of_state = nnx.split(model, nnx.Param, ...)
  shardings = dict(nnx.to_flat_state(state_shardings(state, mesh)))
  state = dict(nnx.to_flat_state(state))
  t_start = time.perf_counter()
  paths, values = [], []
  for path, val in flax.traverse_util.flatten_dict(params).items():
    path = _to_int_path(path[:-1] if path[-1] == "value" else path)
    if path not in state:
      raise ValueError(f"Checkpoint {name} param {path} is not a model param.")
    paths.append(path)
    values.append(np.asarray(val) if dtype is None else np.asarray(val).astype(dtype, copy=False))
  if len(paths) != len(state):
    missing = sorted(set(state) - set(paths))
    raise ValueError(f"Checkpoint {name}_state misses {len(missing)} params, e.g. {missing[:3]}.")
  arrays = jax.device_put(values, [shardings[path].value for path in paths])
  jax.block_until_ready(arrays)
  for path, array in zip(paths, arrays):
    state[path].value = array
  num_bytes = sum(v.nbytes for v in values)
  max_logging.log(f"{name} ({num_bytes / 2**30:.2f} GiB) on device in {time.perf_counter() - t_start:.1f}s")
  return nnx.merge(graphdef, nnx.from_flat_state(state), rest_of_state)


class MingImagePipeline(DiffusionPipeline):
  """Ming-Image text-to-image pipeline (see the module docstring)."""

  _transformer_keys = ["transformer"]

  def __init__(
      self,
      config,
      transformer: Optional[MingImageTransformer],
      *,
      mesh: Mesh,
      vae_mesh: Mesh,
      vae=None,
      text_encoder: Optional[nnx.Module] = None,  # MingTextEncoder (Design) or MingTextEncoderV3 (TinyV3)
      connector: Optional[MingConnector] = None,
      conditioner: Optional[MingConditioner] = None,
      tokenizer=None,
      llm_config: Optional[dict] = None,
      vision_encoder: Optional[nnx.Module] = None,  # MingVisionEncoderV3 (TinyV3 image editing)
      image_processor_config: Optional[dict] = None,
  ):
    self.config = config
    self.transformer = transformer
    self.mesh = mesh
    self.vae_mesh = vae_mesh
    self.vae = vae
    self.text_encoder = text_encoder
    self.connector = connector
    self.conditioner = conditioner
    self.tokenizer = tokenizer
    self.llm_config = llm_config or {}
    self.vision_encoder = vision_encoder
    self.image_processor_config = image_processor_config or {}
    self.vae_scaling_factor = float(getattr(config, "vae_scaling_factor", 8.0064))
    self.vae_shift_factor = float(getattr(config, "vae_shift_factor", 0.0))
    self.vae_scale_factor_spatial = 8  # 2 ** len(temperal_downsample)
    self._prompt_embeds_cache = {}
    self._edit_image_cache = {}
    self._vae_encode_fn = None

  # --------------------------------------------------------------------------------------------------------------------
  # Loading
  # --------------------------------------------------------------------------------------------------------------------

  @classmethod
  def _snapshot_dir(cls, config) -> str:
    """Local HF snapshot (tokenizer files and chat template live in `mllm/`)."""
    path = config.pretrained_model_name_or_path
    if os.path.isdir(path):
      return path
    cache_dir = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", "/dev/shm/hf_cache"), "maxdiffusion"
    )
    token = getattr(config, "hf_access_token", None) or None  # None -> huggingface_hub falls back to $HF_TOKEN
    return snapshot_download(
        path,
        cache_dir=cache_dir,
        token=token,
        allow_patterns=["mllm/*.json", "mllm/*.py", "mllm/*.txt", "mllm/*.jinja"],
    )

  @staticmethod
  def text_encoder_module(config):
    """The text-encoder module (model class + tokenizer / input helpers) for `config.model_name`."""
    if config.model_name not in TEXT_ENCODER_MODULES:
      raise ValueError(f"No Ming-Image text encoder for model_name '{config.model_name}': {sorted(TEXT_ENCODER_MODULES)}")
    return importlib.import_module(f"maxtext.m3.models.ming_image.{TEXT_ENCODER_MODULES[config.model_name][0]}")

  @classmethod
  def text_encoder_class(cls, config):
    return getattr(cls.text_encoder_module(config), TEXT_ENCODER_MODULES[config.model_name][1])

  @classmethod
  def load_text_components(cls, config, mesh: Mesh, rngs: nnx.Rngs, restored_checkpoint):
    """MLLM, connector and conditioning head on `mesh`, tensor parallel (`text_encoder_logical_axis_rules`).

    They run at `text_encoder_precision` (default HIGHEST) in `text_encoder_dtype` (default float32): the connector has
    activations in the thousands, and TPU DEFAULT precision (one bf16 pass, even for float32 inputs) scrambles the
    generation-query features (`cap_feats`) enough for the DiT to ignore the prompt. Only ~1.4B params are active, so
    this costs little next to the denoising loop.
    """
    dtype = jnp.dtype(getattr(config, "text_encoder_dtype", "float32"))
    precision = jax.lax.Precision[str(getattr(config, "text_encoder_precision", "HIGHEST")).upper()]
    llm_sharding = WanSharding.from_rules(config.text_encoder_logical_axis_rules, WAN_MESH_AXES)
    connector_sharding = WanSharding.from_rules(config.connector_logical_axis_rules, WAN_MESH_AXES)
    components = {}
    for name, model_cls, sharding in (
        ("mllm", cls.text_encoder_class(config), llm_sharding),
        ("connector", MingConnector, connector_sharding),
        ("mlp", MingConditioner, connector_sharding),
    ):
      params, model_config = _restored_component(restored_checkpoint, name, model_cls)
      model_config = _architecture_config(model_config)

      def factory(rngs, model_cls=model_cls, model_config=model_config, sharding=sharding):
        return model_cls(
            **model_config, dtype=dtype, weights_dtype=dtype, precision=precision, sharding=sharding, rngs=rngs
        )

      components[name] = _place_params(factory, params, mesh, dtype, rngs, name)
      if name == "mllm":  # BailingMoeV2 (Design) stores `llm_config`, BailingMoeV3VL (TinyV3) `text_config`.
        components["llm_config"] = dict(model_config.get("llm_config") or model_config.get("text_config") or {})
    return components

  @staticmethod
  def is_edit(config) -> bool:
    return getattr(config, "model_type", "T2I") == "I2I"

  @classmethod
  def load_vision_encoder(cls, config, mesh: Mesh, rngs: nnx.Rngs, restored_checkpoint):
    """The edit vision tower (`vision` component), like the MLLM in `text_encoder_dtype` / `text_encoder_precision`."""
    if config.model_name not in ("ming-image-tinyv3",):
      raise NotImplementedError(f"Image editing is only implemented for ming-image-tinyv3, got '{config.model_name}'.")
    dtype = jnp.dtype(getattr(config, "text_encoder_dtype", "float32"))
    precision = jax.lax.Precision[str(getattr(config, "text_encoder_precision", "HIGHEST")).upper()]
    sharding = WanSharding.from_rules(config.text_encoder_logical_axis_rules, WAN_MESH_AXES)
    model_cls = vision_encoder_ming_v3.MingVisionEncoderV3
    params, model_config = _restored_component(restored_checkpoint, "vision", model_cls)
    model_config = _architecture_config(model_config)

    def factory(rngs):
      return model_cls(
          **model_config, dtype=dtype, weights_dtype=dtype, precision=precision, sharding=sharding, rngs=rngs
      )

    return _place_params(factory, params, mesh, dtype, rngs, "vision")

  @classmethod
  def load_transformer(cls, config, mesh: Mesh, rngs: nnx.Rngs, restored_checkpoint):
    """The diffusion transformer, sharded by `logical_axis_rules`."""
    params, model_config = _restored_component(restored_checkpoint, "transformer", MingImageTransformer)
    model_config = _architecture_config(model_config)
    sharding = WanSharding.from_rules(config.logical_axis_rules, WAN_MESH_AXES)
    weights_dtype = jnp.dtype(config.weights_dtype)
    params = jax.tree_util.tree_map_with_path(lambda p, x: cast_with_exclusion(p, x, weights_dtype), params)

    def factory(rngs):
      return MingImageTransformer(
          **model_config,
          sharding=sharding,
          dtype=jnp.dtype(config.activations_dtype),
          weights_dtype=weights_dtype,
          attention=config.attention,
          precision=get_precision(config),
          flash_block_sizes=get_flash_block_sizes(config),
          flash_min_seq_length=getattr(config, "flash_min_seq_length", 4096),
          rngs=rngs,
      )

    with jax.set_mesh(mesh):
      return _place_params(factory, params, mesh, None, rngs, "transformer")

  @classmethod
  def _load_and_init(
      cls,
      config,
      restored_checkpoint=None,
      load_vae=True,
      load_text_encoder=True,
      load_transformer=True,
      load_scheduler=True,
  ):
    del load_scheduler  # The flow-matching sigmas are computed in closed form (see `flow_match_sigmas`).
    mesh = create_wan_mesh(config)
    total_devices = math.prod(mesh.devices.shape)
    vae_spatial = getattr(config, "vae_spatial", -1)
    vae_spatial = total_devices if vae_spatial == -1 else vae_spatial
    vae_mesh = Mesh(mesh.devices.flatten().reshape(total_devices // vae_spatial, vae_spatial), VAE_MESH_AXES)
    rngs = nnx.Rngs(jax.random.key(config.seed))

    vae = None
    if load_vae:
      max_logging.log("Loading VAE")
      vae, _ = WanPipeline.load_vae(mesh.devices, vae_mesh, rngs, config, restored_checkpoint=restored_checkpoint)
    text = {}
    tokenizer = None
    vision_encoder, image_processor_config = None, None
    if load_text_encoder:
      max_logging.log("Loading tokenizer, MLLM text encoder, connector and conditioning head")
      mllm_dir = os.path.join(cls._snapshot_dir(config), "mllm")
      tokenizer = cls.text_encoder_module(config).load_tokenizer(mllm_dir)
      text = cls.load_text_components(config, mesh, rngs, restored_checkpoint)
      if cls.is_edit(config):
        max_logging.log("Loading vision encoder (image editing)")
        vision_encoder = cls.load_vision_encoder(config, mesh, rngs, restored_checkpoint)
        processor_path = os.path.join(mllm_dir, "preprocessor_config.json")
        if os.path.isfile(processor_path):
          with open(processor_path, "r", encoding="utf-8") as f:
            image_processor_config = json.load(f)
    transformer = None
    if load_transformer:
      max_logging.log("Loading diffusion transformer")
      transformer = cls.load_transformer(config, mesh, rngs, restored_checkpoint)

    pipeline = cls(
        config,
        transformer,
        mesh=mesh,
        vae_mesh=vae_mesh,
        vae=vae,
        text_encoder=text.get("mllm"),
        connector=text.get("connector"),
        conditioner=text.get("mlp"),
        tokenizer=tokenizer,
        llm_config=text.get("llm_config"),
        vision_encoder=vision_encoder,
        image_processor_config=image_processor_config,
    )
    return pipeline, transformer

  # --------------------------------------------------------------------------------------------------------------------
  # Conditioning
  # --------------------------------------------------------------------------------------------------------------------

  def _text_length(self, num_tokens: int) -> int:
    """Smallest configured static length bucket that holds `num_tokens` (+ the query block)."""
    buckets = sorted(getattr(self.config, "text_length_buckets", None) or [self.config.max_sequence_length])
    for bucket in buckets:
      if num_tokens <= bucket:
        return bucket
    return buckets[-1]

  def encode_prompt(self, prompt: Union[str, List[str]], image: Optional[Image.Image] = None, image_key=None):
    """Returns `(cap_feats, cap_mask, cap_feats_2, cap2_mask)` for a batch of prompts (cached per prompt tuple).

    With an `image` (editing; `image_key` identifies it in the cache), each prompt is an instruction about it.
    """
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    cache_key = (tuple(prompts), image_key)
    if cache_key in self._prompt_embeds_cache:
      return self._prompt_embeds_cache[cache_key]

    text_module = self.text_encoder_module(self.config)
    num_query = self.conditioner.query_tokens.shape[0]
    vision_mask = vision_embeds = None
    if image is None:
      token_ids = [text_module.format_t2i_prompt(p, self.tokenizer) for p in prompts]
      length = self._text_length(max(len(t) for t in token_ids) + num_query + 2)
      samples = [text_module.build_t2i_inputs(t, length, self.llm_config) for t in token_ids]
    else:
      vision_embeds, grid_thw = self.encode_image(image)
      num_image_tokens = vision_embeds.shape[0]
      token_ids = [text_module.format_edit_prompt(p, num_image_tokens, self.tokenizer) for p in prompts]
      num_tokens = max(len(t) for t in token_ids) + num_query + 2
      length = max(self._text_length(num_tokens), -(-num_tokens // 256) * 256)  # images can exceed the buckets
      samples = [text_module.build_edit_inputs(t, length, self.llm_config, grid_thw) for t in token_ids]
    batch = {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}
    batch["position_ids"] = np.moveaxis(batch["position_ids"], 0, 1)  # [B, 3, L] -> [3, B, L]
    if image is not None:
      vision_mask = jnp.asarray(batch["vision_mask"])

    llm_graphdef, llm_state = nnx.split(self.text_encoder)
    cond_graphdef, cond_state = nnx.split(self.conditioner)
    conn_graphdef, conn_state = nnx.split(self.connector)
    with jax.set_mesh(self.mesh):
      cap_feats, cap_feats_2 = text_encoder_forward_pass(
          llm_graphdef,
          llm_state,
          cond_graphdef,
          cond_state,
          conn_graphdef,
          conn_state,
          jnp.asarray(batch["input_ids"]),
          jnp.asarray(batch["position_ids"]),
          jnp.asarray(batch["attention_mask"]),
          jnp.asarray(batch["image_mask"]),
          jnp.asarray(batch["gen_mask"]),
          jnp.asarray(batch["prompt_mask"]),
          vision_mask,
          vision_embeds,
      )
    cap_mask = jnp.ones(cap_feats.shape[:2], dtype=bool)
    # Reference: directvlm states are cut at the batch's last prompt token (`directvlm_max_valid_ind`); every position
    # before it is a DiT caption token (non-prompt positions zeroed by the mask multiply).
    prompt_mask = batch["prompt_mask"].astype(bool)
    valid_len = int(np.max(np.where(prompt_mask.any(axis=0))[0])) + 1
    cap2_mask = jnp.asarray(np.broadcast_to(np.arange(length)[None, :] < valid_len, prompt_mask.shape))
    out = (cap_feats, cap_mask, cap_feats_2, cap2_mask)
    if not aot_cache.in_warmup():  # Defensive: never cache conditioning computed during a zero-exec warmup.
      if len(self._prompt_embeds_cache) >= 16:
        self._prompt_embeds_cache.pop(next(iter(self._prompt_embeds_cache)))
      self._prompt_embeds_cache[cache_key] = out
    return out

  # --------------------------------------------------------------------------------------------------------------------
  # Image editing inputs
  # --------------------------------------------------------------------------------------------------------------------

  def edit_image(self) -> tuple[Image.Image, str]:
    """The edit input image from `config.image_path` (loaded once) and its cache key."""
    path = getattr(self.config, "image_path", "")
    if not path:
      raise ValueError("model_type 'I2I' (image editing) needs `image_path`.")
    if path not in self._edit_image_cache:
      self._edit_image_cache[path] = load_edit_image(path)
    return self._edit_image_cache[path], path

  def encode_image(self, image: Image.Image) -> tuple[jax.Array, tuple[int, int, int]]:
    """Input image -> (`[N, llm hidden]` vision-encoder embeddings, ViT grid_thw), as the reference processor."""
    if self.vision_encoder is None:
      raise ValueError("Image editing needs the vision encoder (load the pipeline with model_type 'I2I').")
    cfg = self.image_processor_config
    merge_size = int(cfg.get("merge_size", 2))
    pixel_values, grid_thw = vision_encoder_ming_v3.preprocess_image(
        image,
        patch_size=int(cfg.get("patch_size", 16)),
        temporal_patch_size=int(cfg.get("temporal_patch_size", 2)),
        merge_size=merge_size,
        min_pixels=int(cfg.get("min_pixels", vision_encoder_ming_v3.MIN_PIXELS)),
        max_pixels=int(cfg.get("max_pixels", vision_encoder_ming_v3.MAX_PIXELS)),
        image_mean=cfg.get("image_mean", vision_encoder_ming_v3.IMAGE_MEAN),
        image_std=cfg.get("image_std", vision_encoder_ming_v3.IMAGE_STD),
    )
    side = math.isqrt(self.vision_encoder.visual.pos_embed.shape[0])
    pos = vision_encoder_ming_v3.vision_position_inputs(grid_thw, side, merge_size)
    graphdef, state = nnx.split(self.vision_encoder)
    with jax.set_mesh(self.mesh):
      embeds = vision_encoder_forward_pass(
          graphdef,
          state,
          jnp.asarray(pixel_values),
          jnp.asarray(pos["pos_index"]),
          jnp.asarray(pos["pos_weight"]),
          jnp.asarray(pos["rope_pos"]),
      )
    return embeds, grid_thw

  def encode_reference_latents(self, image: Image.Image, size: tuple[int, int]) -> jax.Array:
    """Reference latents `[1, H/8, W/8, C]` (float32) of the edit input resized to `size` (the output bucket)."""
    pixels = reference_image_pixels(image, size)[None, None]  # [1, T=1, H, W, 4]
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      if self._vae_encode_fn is None:
        self._vae_encode_fn = jax.jit(partial(vae_encode_mode, graphdef))
      latents = self._vae_encode_fn(state, rest_of_state, jnp.asarray(pixels, jnp.dtype(self.config.vae_dtype)))
    return (latents[:, 0].astype(jnp.float32) - self.vae_shift_factor) * self.vae_scaling_factor

  # --------------------------------------------------------------------------------------------------------------------
  # Sampling
  # --------------------------------------------------------------------------------------------------------------------

  def prepare_latents(self, batch_size: int, height: int, width: int) -> jax.Array:
    """Initial float32 Gaussian latents, channel-last (B, H/8, W/8, C)."""
    num_channels = self.transformer.in_channels
    shape = (batch_size, height // self.vae_scale_factor_spatial, width // self.vae_scale_factor_spatial, num_channels)
    return jax.random.normal(jax.random.key(self.config.seed), shape, dtype=jnp.float32)

  def _decode(self, latents: jax.Array, trace: dict) -> np.ndarray:
    """latents (B, h, w, C) -> uint8 RGBA images (B, H, W, 4)."""
    t_start = time.perf_counter()
    latents = latents / self.vae_scaling_factor + self.vae_shift_factor
    latents = latents[:, None].astype(jnp.dtype(self.config.vae_dtype))  # (B, T=1, h, w, C)
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      images = vae_decode_pass(graphdef, state, rest_of_state, latents)
      images.block_until_ready()
    trace["vae_decode_tpu"] = time.perf_counter() - t_start
    images = np.asarray(jax.device_get(images))
    trace["vae_decode"] = time.perf_counter() - t_start
    return images[:, 0]  # drop the frame axis

  def __call__(
      self,
      prompt: Union[str, List[str]],
      negative_prompt: Optional[Union[str, List[str]]] = None,
      height: Optional[int] = None,
      width: Optional[int] = None,
      num_inference_steps: Optional[int] = None,
      guidance_scale: Optional[float] = None,
      **unused_kwargs,
  ):
    """Generates images; returns `(uint8 images (B, H, W, 4), trace)`.

    `negative_prompt` is ignored: the reference negative conditioning is all zeros. With `model_type: I2I` the prompt is
    an edit instruction for `config.image_path`; height / width then follow the input image (reference buckets).
    """
    del negative_prompt, unused_kwargs
    edit = self.is_edit(self.config)
    image = image_key = resize = None
    if edit:
      image, image_key = self.edit_image()
      (height, width), resize = edit_sizes(image.height, image.width)
    height = height or self.config.height
    width = width or self.config.width
    num_inference_steps = num_inference_steps or self.config.num_inference_steps
    guidance_scale = self.config.guidance_scale if guidance_scale is None else guidance_scale
    multiple = 2 * self.vae_scale_factor_spatial
    if height % multiple or width % multiple:
      raise ValueError(f"height and width must be multiples of {multiple}, got {height}x{width}.")
    trace = {}

    t_start = time.perf_counter()
    cap_feats, cap_mask, cap_feats_2, cap2_mask = self.encode_prompt(prompt, image, image_key)
    jax.block_until_ready(cap_feats)
    trace["conditioning"] = time.perf_counter() - t_start

    batch_size = cap_feats.shape[0]
    ref_latents = None
    if edit:
      t_start = time.perf_counter()
      ref_latents = self.encode_reference_latents(image, (height, width))
      ref_latents = jnp.broadcast_to(ref_latents, (batch_size, *ref_latents.shape[1:])).astype(self.transformer.dtype)
      jax.block_until_ready(ref_latents)
      trace["vae_encode"] = time.perf_counter() - t_start
    latents = self.prepare_latents(batch_size, height, width)
    image_seq_len = (latents.shape[1] // 2) * (latents.shape[2] // 2)  # noisy tokens only, as the reference
    sigmas = flow_match_sigmas(num_inference_steps, image_seq_len)
    do_cfg = guidance_scale > 1.0

    t_start = time.perf_counter()
    graphdef, state, rest_of_state = nnx.split(self.transformer, nnx.Param, ...)
    with jax.set_mesh(self.mesh):
      for i in range(num_inference_steps):
        latents = transformer_euler_step(
            graphdef,
            state,
            rest_of_state,
            latents,
            jnp.float32(sigmas[i]),
            jnp.float32(sigmas[i + 1]),
            cap_feats.astype(self.transformer.dtype),
            cap_mask,
            cap_feats_2.astype(self.transformer.dtype),
            cap2_mask,
            jnp.float32(guidance_scale),
            ref_latents,
            do_cfg=do_cfg,
        )
      latents.block_until_ready()
    trace["denoise_total"] = time.perf_counter() - t_start

    images = self._decode(latents, trace)
    if edit:
      images = self._resize_edit_output(images, resize)
    return images, trace

  @staticmethod
  def _resize_edit_output(images: np.ndarray, resize: tuple[int, int]) -> np.ndarray:
    """Reference edit output: LANCZOS resize of the bucket-sized RGBA images to `resize` (H, W)."""
    if tuple(images.shape[1:3]) == tuple(resize):
      return images
    size = (resize[1], resize[0])
    return np.stack([np.asarray(Image.fromarray(im).resize(size, Image.Resampling.LANCZOS)) for im in images])
