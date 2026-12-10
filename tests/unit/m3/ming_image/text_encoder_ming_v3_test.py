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

"""Tests for the Ming-Image-0.1-TinyV3 MLLM text encoder (`text_encoder_ming_v3.py`, BailingMoeV3).

Parity tests run the BailingMoeV3 PyTorch reference (`modeling_bailing_moe_v3.py` of `inclusionAI/Ming-3.0-audio-tiny`,
in `MING_V3_REF_DIR`; fla kernels rebound to CPU PyTorch code) with random weights loaded into both models through
`mllm_param_mapping`; skipped when the reference, torch or fla are unavailable. Snapshot tests need the TinyV3 HF
snapshot (`MING_TINYV3_SNAPSHOT`, default: the maxdiffusion HF cache).
"""

import glob
import inspect
import json
import os
import sys
import types
import unittest

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan (shared sharding utils) needs diffusers.

# pylint: disable=wrong-import-position
from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.models.ming_image import text_encoder_ming_v3
from maxtext.m3.models.ming_image.text_encoder_ming_v3 import (
    MingTextEncoderV3,
    build_t2i_inputs,
    is_mla_layer,
    mllm_param_mapping,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ming_reference_shims

try:
  import torch
except ImportError:
  torch = None
# pylint: enable=wrong-import-position

# The released Ming-Image-0.1-TinyV3-Preview mllm/config.json "text_config".
FULL_TEXT_CONFIG = {
    "image_patch_token": 157157,
    "video_patch_token": 156909,
    "image_start_token": 157158,
    "video_start_token": 157160,
    "num_hidden_layers": 24,
    "hidden_size": 1536,
    "intermediate_size": 4608,
    "eos_token_id": 156895,
    "pad_token_id": 156892,
    "first_k_dense_replace": 1,
    "max_position_embeddings": 262144,
    "moe_intermediate_size": 512,
    "num_experts_per_tok": 8,
    "num_attention_heads": 16,
    "q_lora_rank": 256,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "num_experts": 128,
    "num_key_value_heads": 16,
    "rope_theta": 10000,
    "rms_norm_eps": 1e-06,
    "head_dim": 128,
    "vocab_size": 157184,
    "partial_rotary_factor": 0.5,
    "router_dtype": "fp32",
    "moe_router_enable_expert_bias": True,
    "routed_scaling_factor": 2.5,
    "n_group": 8,
    "topk_group": 4,
    "use_qk_norm": True,
    "score_function": "sigmoid",
    "moe_shared_expert_intermediate_size": 512,
    "layer_group_size": 4,
    "short_conv_kernel_size": 4,
    "gated_attention_proj_granularity_type": "head_wise",
    "no_kda_lora": True,
    "kda_safe_gate": True,
    "kda_lower_bound": -5.0,
    "norm_topk_prob": True,
    "expert_swiglu_limit_list": None,
    "share_expert_swiglu_limit_list": None,
}
FULL_MLLM_CONFIG = {
    "image_token_id": 157157,
    "vision_start_token_id": 157158,
    "vision_end_token_id": 157159,
    "mrope_section": [8, 12, 12],
    "text_config": FULL_TEXT_CONFIG,
}

# Tiny BailingMoeV3: 6 layers with group 4 -> KDA, KDA, KDA, MLA, then the trailing partial group (layers 4, 5) is MLA.
# qk_rope_head_dim stays 64 (= 2 * sum(mrope_section)).
TINY_TEXT_CONFIG = {
    **FULL_TEXT_CONFIG,
    "image_patch_token": 190,
    "image_start_token": 191,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "num_hidden_layers": 6,
    "hidden_size": 64,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "moe_shared_expert_intermediate_size": 48,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "n_group": 4,
    "topk_group": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 16,
    "q_lora_rank": 32,
    "kv_lora_rank": 48,
    "qk_nope_head_dim": 32,
    "v_head_dim": 24,
    "vocab_size": 200,
}
TINY_MLLM_CONFIG = {
    "image_token_id": 190,
    "vision_start_token_id": 191,
    "vision_end_token_id": 192,
    "mrope_section": [8, 12, 12],
    "text_config": TINY_TEXT_CONFIG,
}
ALL_TINY_LAYERS = tuple(range(TINY_TEXT_CONFIG["num_hidden_layers"] + 1))
ATOL = 1e-4


def snapshot_dir():
  """The Ming-Image-0.1-TinyV3-Preview HF snapshot, or None."""
  path = os.environ.get("MING_TINYV3_SNAPSHOT")
  if path:
    return path if os.path.isdir(path) else None
  hits = glob.glob(
      os.path.join(
          os.environ.get("HF_HOME", "/dev/shm/hf_cache"),
          "maxdiffusion/models--inclusionAI--Ming-Image-0.1-TinyV3-Preview/snapshots/*",
      )
  )
  return hits[0] if hits else None


def _param_shapes(model) -> dict:
  params = nnx.state(model, nnx.Param).to_pure_dict()
  return {"-".join(map(str, p)): tuple(v.shape) for p, v in flatten_dict(params).items()}


def init_kwargs(mllm_config: dict) -> dict:
  """The converter's `model_init_config`: the mllm/config.json entries that are constructor arguments."""
  params = set(inspect.signature(MingTextEncoderV3.__init__).parameters) - {"self", "rngs"}
  return {k: v for k, v in mllm_config.items() if k in params}


def make_reference_llm(mbm, cfg: dict, seed: int = 0):
  """A randomly initialized reference `BailingMoeV3ForCausalLM` (eager attention) for `cfg`."""
  config = mbm.BailingMoeV3Config(**cfg)
  config._attn_implementation = "eager"  # pylint: disable=protected-access
  torch.manual_seed(seed)
  model = mbm.BailingMoeV3ForCausalLM(config).eval()
  gen = torch.Generator().manual_seed(seed)
  with torch.no_grad():
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
      if name.endswith("inv_freq"):
        continue
      if name.endswith("norm.weight"):
        p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=gen))
      elif name.endswith("expert_bias"):
        p.copy_(0.05 * torch.randn(p.shape, generator=gen))
      elif name.endswith("A_log"):
        p.copy_(torch.log(1.0 + 15.0 * torch.rand(p.shape, generator=gen)))
      elif "word_embeddings" in name:
        p.copy_(torch.randn(p.shape, generator=gen))
      else:
        p.copy_(torch.randn(p.shape, generator=gen) / np.sqrt(p.shape[-1]))
  return config, model


def load_ours(ref_model, mllm_config=None):
  mllm_config = mllm_config or TINY_MLLM_CONFIG
  model = MingTextEncoderV3(
      text_config=mllm_config["text_config"], mrope_section=mllm_config["mrope_section"], rngs=nnx.Rngs(0)
  )
  used = ming_reference_shims.load_with_mapping(
      model, mllm_param_mapping(mllm_config), ming_reference_shims.torch_state(ref_model)
  )
  return model, used


def positions_1d(batch: int, length: int) -> np.ndarray:
  return np.broadcast_to(np.arange(length, dtype=np.int32), (3, batch, length)).copy()


class BuildT2IInputsTest(unittest.TestCase):
  """`build_t2i_inputs` layout (best-effort: Design's query block and positions with the TinyV3 token ids)."""

  def test_layout(self):
    out = build_t2i_inputs([5, 6, 7], 270, FULL_MLLM_CONFIG)
    self.assertEqual(out["input_ids"][:3].tolist(), [5, 6, 7])
    self.assertEqual(out["input_ids"][3], 157158)
    self.assertTrue(np.all(out["input_ids"][4:260] == 157157))
    self.assertEqual(out["input_ids"][260], 157159)
    np.testing.assert_array_equal(out["input_ids"][261:], 156892)
    self.assertEqual(int(out["attention_mask"].sum()), 261)
    self.assertEqual(out["gen_mask"].tolist(), out["image_mask"].tolist())
    self.assertEqual(int(out["gen_mask"].sum()), 256)
    self.assertEqual(out["prompt_mask"].tolist(), [True] * 3 + [False] * 267)
    pos = out["position_ids"]
    np.testing.assert_array_equal(pos[:, :4], np.tile(np.arange(4), (3, 1)))
    np.testing.assert_array_equal(pos[0, 4:260], 4)
    np.testing.assert_array_equal(pos[1, 4:260], 4)
    np.testing.assert_array_equal(pos[2, 4:260], np.arange(256) - 127 + 4)
    np.testing.assert_array_equal(pos[:, 260], 5)
    # A bare text_config gives the same ids (vision_end = image_patch_token + 2).
    out_text = build_t2i_inputs([5, 6, 7], 270, FULL_TEXT_CONFIG)
    for k, v in out.items():
      np.testing.assert_array_equal(out_text[k], v, err_msg=k)
    with self.assertRaises(ValueError):
      build_t2i_inputs([1] * 20, 270, FULL_MLLM_CONFIG)

  def test_layer_pattern(self):
    cfg = text_encoder_ming_v3.text_cfg(FULL_TEXT_CONFIG)
    self.assertEqual([i for i in range(24) if is_mla_layer(i, cfg)], [3, 7, 11, 15, 19, 23])
    tiny = text_encoder_ming_v3.text_cfg(TINY_TEXT_CONFIG)
    self.assertEqual([is_mla_layer(i, tiny) for i in range(6)], [False, False, False, True, True, True])


class PromptTest(unittest.TestCase):
  """The hard-coded T2I prompt == the TinyV3 chat template rendering; tokenization sanity."""

  def test_prompt_matches_chat_template(self):
    snap = snapshot_dir()
    mllm = os.path.join(snap, "mllm") if snap else ""
    if not os.path.isfile(os.path.join(mllm, "chat_template.jinja")):
      self.skipTest("Ming-Image-0.1-TinyV3 snapshot not available")
    tok = text_encoder_ming_v3.load_tokenizer(mllm)
    with open(os.path.join(mllm, "chat_template.jinja"), "r", encoding="utf-8") as f:
      template = f.read()
    prompt = "A red fox in the snow."
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], chat_template=template, tokenize=False, add_generation_prompt=True
    )
    text = text_encoder_ming_v3.t2i_prompt_text(prompt)
    self.assertEqual(rendered, text)
    self.assertEqual(
        text,
        "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>A red fox in the snow.<|role_end|>"
        "<role>ASSISTANT</role>\n<think></think>",
    )
    ids = text_encoder_ming_v3.format_t2i_prompt(prompt, tok)
    self.assertEqual(ids.count(tok.convert_tokens_to_ids("<|role_end|>")), 2)
    self.assertEqual(ids.count(tok.convert_tokens_to_ids("<role>")), 3)
    self.assertNotEqual(ids[0], tok.convert_tokens_to_ids("<|startoftext|>"))
    self.assertEqual(tok.convert_tokens_to_ids("<|image_pad|>"), 157157)
    self.assertEqual(tok.convert_tokens_to_ids("<|vision_start|>"), 157158)
    self.assertEqual(tok.convert_tokens_to_ids("<|vision_end|>"), 157159)
    self.assertEqual(tok.convert_tokens_to_ids("<|endoftext|>"), 156892)
    self.assertEqual(tok.decode(ids), text)

  def test_edit_prompt_matches_chat_template_and_processor(self):
    """Edit prompt = the jinja render of `[image, instruction]` with the BailingMM2Processor image expansion."""
    snap = snapshot_dir()
    mllm = os.path.join(snap, "mllm") if snap else ""
    if not os.path.isfile(os.path.join(mllm, "chat_template.jinja")):
      self.skipTest("Ming-Image-0.1-TinyV3 snapshot not available")
    tok = text_encoder_ming_v3.load_tokenizer(mllm)
    with open(os.path.join(mllm, "chat_template.jinja"), "r", encoding="utf-8") as f:
      template = f.read()
    prompt = "Make the sky purple."
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": "x.png"}, {"type": "text", "text": prompt}]}],
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
    )
    # `_expand_image_tokens` of processing_bailingmm2.py (inclusionAI/LingSante-3.1-air-VL).
    expanded = rendered.replace(
        "<|vision_start|><|image_pad|><|vision_end|>", "<|vision_start|>" + "<|image_pad|>" * 6 + "<|vision_end|>\n", 1
    )
    self.assertEqual(text_encoder_ming_v3.edit_prompt_text(prompt, 6), expanded)
    ids = text_encoder_ming_v3.format_edit_prompt(prompt, 6, tok)
    self.assertEqual(ids.count(157157), 6)
    self.assertEqual(ids[ids.index(157157) - 1], 157158)
    self.assertEqual(tok.decode(ids), expanded)


class EditInputsTest(unittest.TestCase):
  """`build_edit_inputs`: masks and BailingMoeV3VL 3D positions of an edit prompt."""

  def _inputs(self, grid=(1, 4, 6)):
    n_img = int(np.prod(grid)) // 4
    tokens = [5, 6, 7, 191] + [190] * n_img + [192, 8, 9, 10]
    return tokens, text_encoder_ming_v3.build_edit_inputs(tokens, 64, TINY_MLLM_CONFIG, grid, img_gen_scales=(4,))

  def test_masks(self):
    tokens, inputs = self._inputs()
    n = len(tokens)
    np.testing.assert_array_equal(np.flatnonzero(inputs["vision_mask"]), np.arange(4, 10))
    np.testing.assert_array_equal(np.flatnonzero(inputs["gen_mask"]), np.arange(n + 1, n + 17))
    np.testing.assert_array_equal(inputs["image_mask"], inputs["gen_mask"])
    np.testing.assert_array_equal(np.flatnonzero(inputs["prompt_mask"]), np.arange(n))  # image tokens included
    self.assertEqual(int(inputs["attention_mask"].sum()), n + 18)
    with self.assertRaisesRegex(ValueError, "image tokens"):
      text_encoder_ming_v3.build_edit_inputs(tokens, 64, TINY_MLLM_CONFIG, (1, 4, 8))

  def test_positions(self):
    _, inputs = self._inputs()
    pos = inputs["position_ids"]
    np.testing.assert_array_equal(pos[:, :4], np.broadcast_to(np.arange(4), (3, 4)))
    # Image (2 x 3 merged grid) at text offset 4: t = 4, h = 4 + i - 0, w = 4 + j - 1 (body-diagonal centring).
    np.testing.assert_array_equal(pos[0, 4:10], [4] * 6)
    np.testing.assert_array_equal(pos[1, 4:10], [4, 4, 4, 5, 5, 5])
    np.testing.assert_array_equal(pos[2, 4:10], [3, 4, 5, 3, 4, 5])
    np.testing.assert_array_equal(pos[:, 10], [5, 5, 5])  # <|vision_end|> continues from t_max + 1

  @unittest.skipIf(torch is None, "PyTorch is not installed")
  def test_positions_match_v3vl_get_rope_index(self):
    """vs `BailingMoeV3VLModel.get_rope_index` of the public inclusionAI/Ling-3.2-air (in `MING_V3VL_REF_DIR`)."""
    ref_dir = os.environ.get(
        "MING_V3VL_REF_DIR", os.path.expanduser("~/workspace/diffusion/ming_scratch/edit/v3vl_ref/Ling-3.2-air")
    )
    if not os.path.isfile(os.path.join(ref_dir, "modeling_bailing_moe_v3_vl.py")):
      self.skipTest("BailingMoeV3VL reference (MING_V3VL_REF_DIR) not available")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    ming_reference_shims._install_shims()  # pylint: disable=protected-access
    from transformers.dynamic_module_utils import get_class_from_dynamic_module  # pylint: disable=import-outside-toplevel

    model_cls = get_class_from_dynamic_module("modeling_bailing_moe_v3_vl.BailingMoeV3VLModel", ref_dir)
    vl_config = types.SimpleNamespace(
        image_token_id=190,
        video_token_id=196,
        vision_start_token_id=191,
        video_start_token_id=193,
        vision_config=types.SimpleNamespace(spatial_merge_size=2),
        text_config=types.SimpleNamespace(),
    )
    for grid in ((1, 4, 6), (1, 6, 4), (1, 2, 2)):
      _, inputs = self._inputs(grid)
      ids = torch.from_numpy(inputs["input_ids"][None].astype(np.int64))
      mask = torch.from_numpy(inputs["attention_mask"][None].astype(np.int64))
      expected, _ = model_cls.get_rope_index(
          types.SimpleNamespace(_vl_config=vl_config),
          ids,
          image_grid_thw=torch.tensor([list(grid), [1, 2, 32]]),
          attention_mask=mask,
      )
      valid = inputs["attention_mask"].astype(bool)
      np.testing.assert_array_equal(inputs["position_ids"][:, valid], expected[:, 0].numpy()[:, valid])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ParityTest(unittest.TestCase):
  """Layer-level and full-decoder parity vs `modeling_bailing_moe_v3.py` (fp32, 1D positions)."""

  @classmethod
  def setUpClass(cls):
    cls.mbm = ming_reference_shims.import_reference_v3()
    if cls.mbm is None:
      raise unittest.SkipTest("BailingMoeV3 reference (MING_V3_REF_DIR) / torch / fla not available")
    cls.config, cls.ref = make_reference_llm(cls.mbm, TINY_TEXT_CONFIG)
    cls.model, cls.used = load_ours(cls.ref)

  def _x(self, batch=2, length=11, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, length, TINY_TEXT_CONFIG["hidden_size"], generator=gen)

  def _close(self, ours, theirs, name):
    ours, theirs = np.asarray(ours), theirs.detach().numpy()
    diff = float(np.max(np.abs(ours - theirs)))
    print(f"{name}: max abs diff {diff:.3e} (max |ref| {np.max(np.abs(theirs)):.2f})")
    np.testing.assert_allclose(ours, theirs, atol=ATOL, rtol=ATOL, err_msg=name)

  def test_mapping_uses_all_reference_weights(self):
    ref_keys = set(ming_reference_shims.torch_state(self.ref)) - {"lm_head.weight"}
    self.assertEqual(ref_keys - self.used, set())

  def test_kda_attention(self):
    x = self._x()
    with torch.no_grad():
      theirs = self.ref.model.layers[1].attention(hidden_states=x)[0]
    self._close(self.model.layers[1].attention(jnp.asarray(x.numpy())), theirs, "KDA attention (layer 1)")

  def test_mla_attention(self):
    x = self._x(seed=1)
    batch, length, _ = x.shape
    pos = torch.arange(length)[None].expand(batch, -1)
    mask = torch.full((length, length), torch.finfo(torch.float32).min).triu(1)[None, None].expand(batch, 1, -1, -1)
    with torch.no_grad():
      cos, sin = self.ref.model.rotary_emb(x, pos)
      theirs = self.ref.model.layers[3].attention(hidden_states=x, position_embeddings=(cos, sin), attention_mask=mask)[0]
    model = self.model
    inv_freq = text_encoder_ming_v3.default_inv_freq(model.rope_theta, model.rope_dim)
    jcos, jsin = text_encoder_ming_v3.video_rope_cos_sin(
        jnp.asarray(positions_1d(batch, length)), inv_freq, model.mrope_section, jnp.float32
    )
    np.testing.assert_allclose(np.asarray(jcos), cos.numpy(), atol=1e-6)
    jmask = text_encoder_ming_v3.attention_mask_4d(jnp.ones((batch, length)), causal=True)
    ours = model.layers[3].attention(jnp.asarray(x.numpy()), jcos, jsin, jmask)
    self._close(ours, theirs, "MLA attention (layer 3)")

  def test_moe_and_dense_mlp(self):
    x = self._x(seed=2)
    with torch.no_grad():
      moe = self.ref.model.layers[2].mlp(x)[0]
      dense = self.ref.model.layers[0].mlp(x)
    self._close(self.model.layers[2].mlp(jnp.asarray(x.numpy())), moe, "MoE block (layer 2)")
    self._close(self.model.layers[0].mlp(jnp.asarray(x.numpy())), dense, "dense MLP (layer 0)")

  def test_full_decoder_hidden_states(self):
    """Every HF hidden state (embeddings, each layer output, final norm), right-padded batch with query tokens."""
    gen = torch.Generator().manual_seed(3)
    hidden = TINY_TEXT_CONFIG["hidden_size"]
    lengths = [14, 9]
    length = max(lengths)
    ids = torch.randint(2, 150, (2, length), generator=gen)
    ids[0, 4:8] = 190  # Query-token slots.
    ids[1, 2:5] = 190
    for b, n in enumerate(lengths):
      ids[b, n:] = 0
    attn = torch.tensor([[1] * n + [0] * (length - n) for n in lengths])
    image_mask = (ids == 190).numpy()
    query = torch.randn(4, hidden, generator=gen)
    pos = np.arange(length, dtype=np.int32) * 2 + 3  # Non-trivial 1D positions; ours get t = h = w = pos.
    with torch.no_grad():
      embeds = self.ref.model.word_embeddings(ids)
      for b in range(2):
        slots = np.flatnonzero(image_mask[b])
        embeds[b, slots] = query[: len(slots)]
      out = self.ref(
          inputs_embeds=embeds,
          attention_mask=attn,
          position_ids=torch.from_numpy(pos).long()[None].expand(2, -1),
          use_cache=False,
          output_hidden_states=True,
      )
    self.assertEqual(len(out.hidden_states), TINY_TEXT_CONFIG["num_hidden_layers"] + 1)

    @jax.jit
    def run(model, ids, pos, attn, image_mask, query):  # pylint: disable=too-many-positional-arguments
      return model(ids, pos, attn, image_mask, query_embeds=query, output_layers=ALL_TINY_LAYERS)

    selected, last = run(
        self.model,
        jnp.asarray(ids.numpy()),
        jnp.asarray(np.broadcast_to(pos, (3, 2, length))),
        jnp.asarray(attn.numpy()),
        jnp.asarray(image_mask),
        jnp.asarray(query.numpy()),
    )
    np.testing.assert_array_equal(np.asarray(last), np.asarray(selected[-1]))
    valid = attn.numpy() == 1
    for i, (ours, theirs) in enumerate(zip(selected, out.hidden_states)):
      kind = "embeddings" if i == 0 else ("final norm" if i == len(selected) - 1 else f"layer {i - 1} output")
      mla = i > 0 and is_mla_layer(i - 1, text_encoder_ming_v3.text_cfg(TINY_TEXT_CONFIG))
      name = f"hidden_states[{i}] ({kind}{', MLA' if mla else ', KDA' if i else ''})"
      self._close(np.asarray(ours)[valid], theirs[torch.from_numpy(valid)], name)


class BehaviourTest(unittest.TestCase):
  """mrope, right-padding invariance (random weights, no reference needed)."""

  @classmethod
  def setUpClass(cls):
    cls.model = MingTextEncoderV3(text_config=TINY_TEXT_CONFIG, rngs=nnx.Rngs(0))
    cls.forward = staticmethod(
        jax.jit(lambda m, ids, pos, attn, im, q: m(ids, pos, attn, im, query_embeds=q, output_layers=ALL_TINY_LAYERS))
    )

  def _query(self):
    return jax.random.normal(jax.random.key(1), (256, TINY_TEXT_CONFIG["hidden_size"]))

  def test_mrope(self):
    prompt = list(range(3, 12))
    inputs = build_t2i_inputs(prompt, 272, TINY_MLLM_CONFIG)
    batch = {k: v[:, None] if k == "position_ids" else v[None] for k, v in inputs.items()}
    query = self._query()
    args = (batch["input_ids"], batch["attention_mask"], batch["image_mask"], query)

    def run(pos):
      return self.forward(self.model, args[0], jnp.asarray(pos), args[1], args[2], args[3])

    # (t = h = w reduces to the reference 1D RoPE: covered by ParityTest, which feeds positions_1d.)
    # 3D positions of build_t2i_inputs vs 1D arange: prompt tokens (and <image_start>) keep t = h = w = index, so
    # every token before the first query token is unchanged; KDA layers have no positions; query tokens change.
    sel_3d, _ = run(batch["position_ids"])
    sel_ar, _ = run(positions_1d(1, 272))
    first_query = int(np.flatnonzero(inputs["image_mask"])[0])
    valid = inputs["attention_mask"] == 1
    for i in range(4):  # Embeddings + the three KDA layers before the first MLA layer: position independent.
      np.testing.assert_array_equal(np.asarray(sel_3d[i])[0][valid], np.asarray(sel_ar[i])[0][valid])
    for i in range(4, len(sel_3d)):
      a, b = np.asarray(sel_3d[i])[0], np.asarray(sel_ar[i])[0]
      np.testing.assert_allclose(a[:first_query], b[:first_query], atol=1e-6, err_msg=f"hidden_states[{i}]")
      self.assertGreater(np.max(np.abs(a[inputs["image_mask"]] - b[inputs["image_mask"]])), 1e-3)

  def test_right_padding_invariance(self):
    query = self._query()
    prompts = [list(range(3, 12)), list(range(20, 40))]
    alone = []
    for p in prompts:
      n = len(p) + 258
      x = build_t2i_inputs(p, n, TINY_MLLM_CONFIG)
      sel, _ = self.forward(
          self.model,
          x["input_ids"][None],
          x["position_ids"][:, None],
          x["attention_mask"][None],
          x["image_mask"][None],
          query,
      )
      alone.append([np.asarray(s)[0] for s in sel])
    length = len(prompts[1]) + 258 + 13
    batch = [build_t2i_inputs(p, length, TINY_MLLM_CONFIG) for p in prompts]
    inputs = {k: np.stack([b[k] for b in batch], axis=-2 if k == "position_ids" else 0) for k in batch[0]}
    sel, _ = self.forward(
        self.model,
        inputs["input_ids"],
        inputs["position_ids"],
        inputs["attention_mask"],
        inputs["image_mask"],
        query,
    )
    for b, p in enumerate(prompts):
      n = len(p) + 258
      for i, s in enumerate(sel):
        np.testing.assert_allclose(np.asarray(s)[b, :n], alone[b][i], atol=1e-5, err_msg=f"row {b} hs[{i}]")


class FullSizeCoverageTest(unittest.TestCase):
  """Abstract full-size model: the mapping covers exactly the params, with matching shapes; HF keys are in the index."""

  def test_mapping_covers_params(self):
    model = nnx.eval_shape(lambda: MingTextEncoderV3(rngs=nnx.Rngs(0), **init_kwargs(FULL_MLLM_CONFIG)))
    shapes = _param_shapes(model)
    mapping, hooks = mllm_param_mapping(FULL_MLLM_CONFIG)
    self.assertEqual(set(mapping), set(shapes))
    self.assertTrue(set(hooks) <= set(mapping))
    self.assertEqual(shapes["layers-1-mlp-experts-gate_proj"], (128, 1536, 512))
    self.assertEqual(shapes["layers-1-attention-q_conv1d-weight"], (4, 2048))
    self.assertEqual(shapes["layers-3-attention-q_b_proj-kernel"], (256, 3072))
    self.assertEqual(shapes["layers-3-attention-kv_b_proj-kernel"], (512, 4096))
    self.assertEqual(shapes["layers-3-attention-g_proj-kernel"], (1536, 16))
    self.assertEqual(shapes["layers-0-mlp-gate_proj-kernel"], (1536, 4608))
    self.assertEqual(shapes["layers-1-mlp-shared_experts-gate_proj-kernel"], (1536, 512))
    self.assertEqual(len(mapping["layers-23-mlp-experts-down_proj"]), 128)
    conv = np.arange(2048 * 4, dtype=np.float32).reshape(2048, 1, 4)
    np.testing.assert_array_equal(hooks["layers-1-attention-q_conv1d-weight"](conv, (4, 2048)), conv[:, 0].T)

  def test_hf_keys_and_shapes_match_checkpoint(self):
    snap = snapshot_dir()
    mllm = os.path.join(snap, "mllm") if snap else ""
    if not os.path.isfile(os.path.join(mllm, "model.safetensors.index.json")):
      self.skipTest("Ming-Image-0.1-TinyV3 snapshot not available")
    from safetensors import safe_open  # pylint: disable=import-outside-toplevel

    with open(os.path.join(mllm, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
      weight_map = json.load(f)["weight_map"]
    with open(os.path.join(mllm, "config.json"), "r", encoding="utf-8") as f:
      hf_config = json.load(f)
    init = init_kwargs(hf_config)
    mapping, hooks = mllm_param_mapping(hf_config)
    hf_keys = set()
    for v in mapping.values():
      hf_keys.update(v if isinstance(v, list) else [v])
    self.assertEqual(hf_keys - set(weight_map), set())
    text_keys = {k for k in weight_map if k.startswith("model.") and not k.startswith("model.visual.")}
    self.assertEqual(text_keys - hf_keys, set())  # Every text weight is used.
    shapes = _param_shapes(nnx.eval_shape(lambda: MingTextEncoderV3(rngs=nnx.Rngs(0), **init)))
    self.assertEqual(set(mapping), set(shapes))
    handles = {}

    def hf_shape(key):
      if weight_map[key] not in handles:
        handles[weight_map[key]] = safe_open(os.path.join(mllm, weight_map[key]), "np")
      return tuple(handles[weight_map[key]].get_slice(key).get_shape())

    for mt_key, hf in mapping.items():
      hf0 = hf[0] if isinstance(hf, list) else hf
      fake = np.broadcast_to(np.float32(0), hf_shape(hf0))  # Zero-stride: no allocation.
      target = shapes[mt_key][1:] if isinstance(hf, list) else shapes[mt_key]
      got = hooks[mt_key](fake, target).shape if mt_key in hooks else fake.shape
      self.assertEqual(tuple(got), tuple(target), mt_key)


if __name__ == "__main__":
  unittest.main()
