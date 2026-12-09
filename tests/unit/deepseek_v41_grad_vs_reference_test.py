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

"""Forward + backward parity of the full MaxText DeepSeek-V4.1 model against the plain-PyTorch reference.

The inline plain-PyTorch reference (`_RefTransformer` in `tests/unit/deepseek_v41_vs_reference_test.py`) is
differentiated with torch autograd; MaxText with `jax.value_and_grad` through the whole Transformer (embedding,
hyper-connected layers with engram / sliding-window / compressed KV / indexer / candidate blocks, MoE, final hc
collapse + norm + head). Both compute the mean next-token cross entropy of the same random tokens with the same
weights in float32, and every parameter gradient is compared after mapping it into the reference layout.

The upstream code is inference only, so the reference gradient is the exact gradient of the reference forward: the
indexer top-k / candidate selections are discrete, so the indexer projections get no gradient on either side.

Needs PyTorch and the DeepSeek-V4.1 tokenizer; skipped in regular CI (ignored in pytest.ini, marked scheduled_only).
Pure-JAX tests that need neither PyTorch nor a tokenizer are in `deepseek_v41_test.py`.

  DEEPSEEK_V41_TOKENIZER=<dir with tokenizer.json> python -m pytest tests/unit/deepseek_v41_grad_vs_reference_test.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.layers import engram_deepseek41
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils

torch = pytest.importorskip("torch")
# pylint: disable=wrong-import-position
from tests.unit import deepseek_v41_vs_reference_test as ref_test

# pylint: enable=wrong-import-position

# Requires PyTorch + HF tokenizer; fast pure-JAX PR-CI coverage lives in tests/unit/deepseek_v41_test.py.
pytestmark = [pytest.mark.cpu_only, pytest.mark.scheduled_only]

TOKENIZER = os.environ.get("DEEPSEEK_V41_TOKENIZER", "deepseek-ai/DeepSeek-V4.1-Flash")
SEQ = ref_test.SEQ
BATCH = 2

# Reuse the 14-layer mini layout (repeating groups twice so scanned stacks really stack) from ref_test.
REF_ARGS = {
    **ref_test.REF_ARGS,
    **ref_test.MINI_LAYOUT,
    "n_routed_experts": 8,
}

_SAVED_MATMUL_PRECISION = None


def setUpModule():
  global _SAVED_MATMUL_PRECISION  # pylint: disable=global-statement
  _SAVED_MATMUL_PRECISION = jax.config.jax_default_matmul_precision
  jax.config.update("jax_default_matmul_precision", "highest")


def tearDownModule():
  jax.config.update("jax_default_matmul_precision", _SAVED_MATMUL_PRECISION)


def _engram_rows():
  return tuple(
      sum(sum(per_ngram) for per_ngram in layer)
      for layer in engram_deepseek41.engram_primes(
          REF_ARGS["engram_layer_ids"],
          REF_ARGS["engram_max_ngram_size"],
          REF_ARGS["engram_n_heads"],
          REF_ARGS["engram_vocab_size"],
      )
  )


def _maxtext_config(ckpt_dir, scan_layers, **overrides):
  """Builds a tiny DeepSeek-V4.1 MaxText config matching `REF_ARGS`."""
  return ref_test._maxtext_config(  # pylint: disable=protected-access
      run_name="deepseek41_grad_test",
      num_experts=REF_ARGS["n_routed_experts"],
      base_num_decoder_layers=REF_ARGS["n_layers"],
      compress_ratios=list(REF_ARGS["compress_ratios"]),
      ds41_kv_source_layers=list(REF_ARGS["kv_source_layers"]),
      ds41_index_source_layers=list(REF_ARGS["index_source_layers"]),
      ds41_candidate_source_layer=REF_ARGS["candidate_source_layer"],
      ds41_engram_layers=list(REF_ARGS["engram_layer_ids"]),
      tokenizer_path=TOKENIZER,
      scan_layers=scan_layers,
      load_parameters_path=ckpt_dir,
      source_checkpoint_layout="safetensors_dynamic",
      **overrides,
  )


def _np(x) -> np.ndarray:
  return np.asarray(jax.device_get(x), dtype=np.float32)


def _xent(logits, targets):
  """Mean next-token cross entropy (float32), identical formula on both sides."""
  logz = jax.nn.logsumexp(logits, axis=-1)
  picked = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
  return jnp.mean(logz - picked)


def _layer_param_views(spec, get):
  """(reference name, MaxText array -> reference-layout array) for one layer; `get(path)` reads a MaxText leaf."""
  i = spec.layer_id
  ref = f"layers.{i}"

  def t(path):  # torch Linear [out, in] <- kernel [in, *out]
    w = get(path)
    return w.reshape(w.shape[0], -1).T

  out = {
      f"{ref}.attn_norm.weight": get("pre_self_attention_layer_norm/scale"),
      f"{ref}.ffn_norm.weight": get("post_self_attention_layer_norm/scale"),
      f"{ref}.attn.wq_a.weight": t("self_attention/wq_a/kernel"),
      f"{ref}.attn.q_norm.weight": get("self_attention/q_norm/scale"),
      f"{ref}.attn.wq_b.weight": t("self_attention/wq_b/kernel"),
      f"{ref}.attn.wkv.weight": t("self_attention/wkv/kernel"),
      f"{ref}.attn.kv_norm.weight": get("self_attention/kv_norm/scale"),
      # [g, d, r] -> [g * r, d]
      f"{ref}.attn.wo_a.weight": np.transpose(get("self_attention/o_a_proj/kernel"), (0, 2, 1)).reshape(
          -1, get("self_attention/o_a_proj/kernel").shape[1]
      ),
      f"{ref}.attn.wo_b.weight": t("self_attention/o_b_proj/kernel"),
      f"{ref}.attn.attn_sink": get("self_attention/sinks"),
      f"{ref}.ffn.gate.weight": t("mlp/MoeBlock_0/gate/kernel"),
      f"{ref}.ffn.shared_experts.w1.weight": t("mlp/shared_experts/wi_0/kernel"),
      f"{ref}.ffn.shared_experts.w3.weight": t("mlp/shared_experts/wi_1/kernel"),
      f"{ref}.ffn.shared_experts.w2.weight": t("mlp/shared_experts/wo/kernel"),
  }
  for name in ("hc_attn", "hc_ffn"):
    out[f"{ref}.{name}_fn"] = get(f"{name}_fn").T
    out[f"{ref}.{name}_base"] = get(f"{name}_base")
    out[f"{ref}.{name}_scale"] = get(f"{name}_scale")
  wi_0, wi_1, wo = (get(f"mlp/MoeBlock_0/{n}") for n in ("wi_0", "wi_1", "wo"))
  for e in range(wi_0.shape[0]):
    out[f"{ref}.ffn.experts.{e}.w1.weight"] = wi_0[e].T
    out[f"{ref}.ffn.experts.{e}.w3.weight"] = wi_1[e].T
    out[f"{ref}.ffn.experts.{e}.w2.weight"] = wo[e].T
  if spec.is_kv_source:
    out[f"{ref}.attn.compressor.wkv.weight"] = t("self_attention/compressor/wkv/kernel")
    if spec.compress_ratio > 1:
      out[f"{ref}.attn.compressor.wgate.weight"] = t("self_attention/compressor/wgate/kernel")
    out[f"{ref}.attn.compressor.norm.weight"] = get("self_attention/compressor/norm/scale")
  if spec.is_index_source:
    out[f"{ref}.attn.indexer.wq_b.weight"] = t("self_attention/indexer/wq_b/kernel")
    out[f"{ref}.attn.indexer.weights_proj.weight"] = t("self_attention/indexer/weights_proj/kernel")
    if spec.is_kv_source:
      out[f"{ref}.attn.indexer.wk.weight"] = t("self_attention/indexer/wk/kernel")
      out[f"{ref}.attn.indexer.k_norm.weight"] = get("self_attention/indexer/k_norm/scale")
  if spec.has_engram:
    out[f"{ref}.engram.embed.weight"] = get("engram/embed")  # padded rows, trimmed by the caller
    out[f"{ref}.engram.wkv.weight"] = t("engram/wkv/kernel")
    out[f"{ref}.engram.q_weight"] = get("engram/q_weight")
    out[f"{ref}.engram.k_weight"] = get("engram/k_weight")
  return out


def maxtext_grads_in_reference_layout(config, flat: dict) -> dict:
  """Maps a flat {'a/b/c': array} MaxText gradient tree onto the reference parameter names and layouts."""
  specs = deepseek41.build_layer_specs(config)
  out = {
      "embed.weight": flat["token_embedder/embedding"],
      "head.weight": flat["decoder/logits_dense/kernel"].T,
      "norm.weight": flat["decoder/decoder_norm/scale"],
  }
  if config.scan_layers:
    for k, segment in enumerate(deepseek41.build_segments(config)):
      for r, group in enumerate(segment.groups):
        for j, layer_id in enumerate(group):
          prefix = f"decoder/segments_{k}/layers_{j}/"

          # Stacked leaves carry the scan axis at param_scan_axis (= 1 for every leaf here).
          def get(p, prefix=prefix, r=r):
            return np.take(flat[prefix + p], r, axis=config.param_scan_axis)

          out.update(_layer_param_views(specs[layer_id], get))
  else:
    for spec in specs:
      prefix = f"decoder/layers_{spec.layer_id}/"
      out.update(_layer_param_views(spec, lambda p, prefix=prefix: flat[prefix + p]))
  return out


class DeepSeek41GradParityTest(unittest.TestCase):
  """Loss and every parameter gradient of the full MaxText model vs torch autograd through the reference."""

  @classmethod
  def setUpClass(cls):
    from safetensors.torch import save_file  # pylint: disable=import-outside-toplevel
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    args = {**REF_ARGS, "engram_num_embeddings": _engram_rows()}
    cls.ref = ref_test._RefTransformer(ref_test._RefArgs(**args), tokenizer)  # pylint: disable=protected-access
    ref_test._init_reference(cls.ref, seed=7)  # pylint: disable=protected-access
    cls.ckpt_dir = tempfile.mkdtemp(prefix="dsv41_grad_")
    state = {k: v.contiguous() for k, v in cls.ref.state_dict().items()}
    save_file(
        state,
        os.path.join(cls.ckpt_dir, "model-00001-of-00001.safetensors"),
        metadata={"format": "pt"},
    )

    # Tokens with lots of repeated n-grams so the engram rows actually collide / get reused.
    g = torch.Generator().manual_seed(11)
    base = torch.randint(0, REF_ARGS["vocab_size"], (BATCH, SEQ // 4), generator=g)
    cls.ids = torch.cat(
        [
            base,
            base,
            torch.randint(0, REF_ARGS["vocab_size"], (BATCH, SEQ // 2), generator=g),
        ],
        dim=1,
    )

    # Reference forward + backward (float32, autograd).
    cls.ref.zero_grad(set_to_none=True)
    with torch.inference_mode():
      inference_logits = cls.ref(cls.ids)
    logits = cls.ref(cls.ids)  # [B, S, V] float32
    np.testing.assert_array_equal(logits.detach().numpy(), inference_logits.numpy())
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
        cls.ids[:, 1:].reshape(-1),
    )
    loss.backward()
    cls.ref_loss = float(loss.detach())
    cls.ref_logits = logits.detach().numpy()
    cls.ref_grads = {
        n: (p.grad.detach().float().numpy() if p.grad is not None else np.zeros(p.shape, np.float32))
        for n, p in cls.ref.named_parameters()
    }

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.ckpt_dir, ignore_errors=True)
    super().tearDownClass()

  def _maxtext_loss_and_grads(self, scan_layers, **overrides):
    """Runs one MaxText forward+backward step and returns `(config, loss, logits, flat_grads)`."""
    config = _maxtext_config(self.ckpt_dir, scan_layers, **overrides)
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
    tokens = jnp.asarray(self.ids.numpy(), jnp.int32)
    # The test runs a global batch of per_device_batch_size * num_devices rows; only the first BATCH are scored.
    gbs = config.global_batch_size_to_train_on
    tokens = jnp.concatenate([tokens, jnp.zeros((gbs - BATCH, SEQ), jnp.int32)], axis=0) if gbs > BATCH else tokens
    positions = jnp.broadcast_to(jnp.arange(SEQ), tokens.shape)
    targets = tokens[:BATCH, 1:]
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def loss_fn(params, rest):
      m = nnx.merge(graphdef, params, rest, copy=True)
      logits = m(
          decoder_input_tokens=tokens,
          decoder_positions=positions,
          decoder_segment_ids=jnp.ones_like(tokens),
          enable_dropout=False,
      )
      return (
          _xent(logits[:BATCH, :-1].astype(jnp.float32), targets),
          logits[:BATCH],
      )

    with jax.set_mesh(mesh):
      (loss, logits), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params, rest)
    flat = {"/".join(str(k) for k in path): _np(v) for path, v in nnx.to_flat_state(grads)}
    return config, float(loss), _np(logits), flat

  def _check(self, scan_layers, rtol=2e-3, **overrides):
    """Asserts MaxText loss, logits, and all mapped parameter gradients match PyTorch autograd."""
    config, loss, logits, flat = self._maxtext_loss_and_grads(scan_layers, **overrides)
    np.testing.assert_allclose(logits, self.ref_logits, rtol=2e-3, atol=2e-3)
    self.assertAlmostEqual(loss, self.ref_loss, delta=1e-4 * max(1.0, abs(self.ref_loss)))

    mt = maxtext_grads_in_reference_layout(config, flat)
    rows = {}
    failures = []
    for name, g_ref in self.ref_grads.items():
      if name.endswith("gate.bias"):
        continue  # selection-only bias: no gradient upstream (a MoEBiasVar, not a Param, in MaxText)
      self.assertIn(name, mt, f"no MaxText gradient mapped for {name}")
      g = mt[name]
      if name.endswith("engram.embed.weight"):
        self.assertTrue(
            np.all(g[g_ref.shape[0] :] == 0),
            f"{name}: padding rows got a gradient",
        )
        g = g[: g_ref.shape[0]]
      self.assertEqual(g.shape, g_ref.shape, name)
      ref_norm = float(np.linalg.norm(g_ref))
      err = float(np.linalg.norm(g - g_ref))
      rel = err / ref_norm if ref_norm > 0 else err
      rows[name] = (ref_norm, rel)
      if rel > rtol and err > 1e-6:
        failures.append(f"{name}: |g_ref|={ref_norm:.3e} rel_err={rel:.3e}")
    worst = sorted(rows.items(), key=lambda kv: -kv[1][1])[:8]
    print(
        f"\n[scan_layers={scan_layers} {overrides}] loss mt={loss:.6f} ref={self.ref_loss:.6f}; "
        f"{len(rows)} grads compared; worst rel errors:"
    )
    for name, (n, rel) in worst:
      print(f"   {name:60s} |g_ref|={n:.3e} rel={rel:.2e}")
    zero_both = [n for n, (norm, _) in rows.items() if norm == 0.0]
    print(
        f"   params with zero gradient in the reference ({len(zero_both)}): "
        f"{sorted({n.split('.', 2)[-1] for n in zero_both})}"
    )
    self.assertFalse(failures, "gradient mismatches:\n" + "\n".join(failures))

  def test_unscanned_dense_moe(self):
    self._check(scan_layers=False)

  def test_scanned_dense_moe(self):
    self._check(scan_layers=True)

  def test_scanned_sparse_matmul_moe(self):
    # The training path: dropless ragged-dot MoE (megablox is a TPU kernel; ragged_dot runs anywhere).
    self._check(scan_layers=True, sparse_matmul=True, megablox=False)

  def test_scanned_chunked_attention(self):
    # Query-chunked attention (5 chunks of 8 positions, window 8): same softmax over fewer keys, per-chunk remat.
    self._check(scan_layers=True, ds41_attention_chunk=8)

  def test_unscanned_chunked_attention_ragged_moe(self):
    # Non-multiple chunk size (40 % 12 != 0) exercises right-padding and slicing alongside ragged MoE.
    self._check(
        scan_layers=False,
        ds41_attention_chunk=12,
        sparse_matmul=True,
        megablox=False,
    )


if __name__ == "__main__":
  unittest.main()
