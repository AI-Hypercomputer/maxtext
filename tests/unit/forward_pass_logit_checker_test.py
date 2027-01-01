# Copyright 2023–2027 Google LLC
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

"""CPU unit tests for forward_pass_logit_checker float64 KL, gate errors, and modality plumbing."""

from __future__ import annotations

import contextlib
import os
import pathlib
import pickle
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import jsonlines
import numpy as np
import pytest
import scipy.special

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils import forward_pass_logit_checker

pytestmark = pytest.mark.cpu_only

_BASE_CONFIG_YML = str(Path(MAXTEXT_CONFIGS_DIR) / "base.yml")


class _NumpyTensorStub:
  """Minimal numpy-backed tensor stub exercising PyTorch KL paths without requiring PyTorch."""

  def __init__(self, arr: np.ndarray):
    self.arr = np.asarray(arr, dtype=np.float32)

  @property
  def shape(self) -> tuple[int, ...]:
    return self.arr.shape

  def __array__(self, dtype=None) -> np.ndarray:
    return np.asarray(self.arr, dtype=dtype)

  def __getitem__(self, idx) -> "_NumpyTensorStub":
    return _NumpyTensorStub(self.arr[idx])

  def reshape(self, *shape: int) -> "_NumpyTensorStub":
    return _NumpyTensorStub(self.arr.reshape(shape))

  def unsqueeze(self, dim: int) -> "_NumpyTensorStub":
    return _NumpyTensorStub(np.expand_dims(self.arr, axis=dim))

  def cpu(self) -> "_NumpyTensorStub":
    return self

  def detach(self) -> "_NumpyTensorStub":
    return self

  def sum(self, dim: int = -1, keepdim: bool = False) -> "_NumpyTensorStub":
    return _NumpyTensorStub(self.arr.sum(axis=dim, keepdims=keepdim))

  def max(self) -> "_NumpyTensorStub":
    return _NumpyTensorStub(np.asarray(self.arr.max(), dtype=np.float32))

  def item(self) -> float:
    return float(self.arr.item())

  def tolist(self):
    return self.arr.tolist()

  def __truediv__(self, other: "_NumpyTensorStub") -> "_NumpyTensorStub":
    return _NumpyTensorStub(self.arr / np.asarray(other))

  def __lt__(self, other: float) -> bool:
    return bool(np.all(self.arr < other))


def _make_fake_torch_and_f():
  """Builds lightweight fake `torch` and `torch.nn.functional` namespaces for torch-free HF-mode tests."""

  def _fake_softmax(x: _NumpyTensorStub, dim: int = -1) -> _NumpyTensorStub:
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=dim, keepdims=True)
    exp = np.exp(shifted)
    return _NumpyTensorStub((exp / np.sum(exp, axis=dim, keepdims=True)).astype(np.float32))

  def _fake_log_softmax(x: _NumpyTensorStub, dim: int = -1) -> _NumpyTensorStub:
    arr = np.asarray(x, dtype=np.float64)
    shifted = arr - np.max(arr, axis=dim, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
    return _NumpyTensorStub((shifted - log_z).astype(np.float32))

  def _fake_kl_div(
      input: _NumpyTensorStub,  # pylint: disable=redefined-builtin
      target: _NumpyTensorStub,
      reduction: str = "mean",
      log_target: bool = False,
  ) -> _NumpyTensorStub:
    del log_target
    log_q = np.asarray(input, dtype=np.float64)
    p = np.asarray(target, dtype=np.float64)
    elem = np.where(p > 0.0, p * (np.log(np.maximum(p, 1e-30)) - log_q), 0.0)
    if reduction == "none":
      return _NumpyTensorStub(elem.astype(np.float32))
    if reduction == "batchmean":
      return _NumpyTensorStub(np.asarray(elem.sum() / p.shape[0], dtype=np.float32))
    return _NumpyTensorStub(np.asarray(elem.mean(), dtype=np.float32))

  fake_torch = types.SimpleNamespace(
      bfloat16="bfloat16",
      float32="float32",
      float16="float16",
      no_grad=contextlib.nullcontext,
      clamp=lambda x, min=None: _NumpyTensorStub(np.clip(np.asarray(x), a_min=min, a_max=None)),
      log=lambda x: _NumpyTensorStub(np.log(np.asarray(x))),
      topk=lambda x, k, dim=-1: (
          _NumpyTensorStub(np.sort(np.asarray(x), axis=dim)[..., ::-1][..., :k]),
          _NumpyTensorStub(np.argsort(np.asarray(x), axis=dim)[..., ::-1][..., :k]),
      ),
  )
  fake_f = types.SimpleNamespace(softmax=_fake_softmax, log_softmax=_fake_log_softmax, kl_div=_fake_kl_div)
  return fake_torch, fake_f


class _FixedLogitsModel(nnx.Module):
  """Minimal NNX module returning fixed logits for deterministic gate tests."""

  def __init__(self, out_logits: np.ndarray):
    self._out = out_logits

  def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      encoder_images: jax.Array | None = None,
      encoder_image_masks: jax.Array | None = None,
      encoder_audios: jax.Array | None = None,
      enable_dropout: bool = False,
  ) -> jax.Array:
    del decoder_input_tokens, decoder_positions, decoder_segment_ids
    del encoder_images, encoder_image_masks, encoder_audios, enable_dropout
    return jnp.asarray(self._out, dtype=jnp.float32)


class _TinyEmbedModel(nnx.Module):
  """Minimal embed+head NNX module with optional encoder_audios pooling."""

  def __init__(self, vocab_size: int = 32, d_model: int = 16, n_mels: int = 0, *, rngs: nnx.Rngs):
    self.embed = nnx.Embed(vocab_size, d_model, rngs=rngs)
    self.audio_proj = nnx.Linear(n_mels, d_model, rngs=rngs) if n_mels > 0 else None
    self.head = nnx.Linear(d_model, vocab_size, rngs=rngs)

  def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
      self,
      decoder_input_tokens: jax.Array,
      decoder_positions: jax.Array | None = None,
      decoder_segment_ids: jax.Array | None = None,
      encoder_images: jax.Array | None = None,
      encoder_image_masks: jax.Array | None = None,
      encoder_audios: jax.Array | None = None,
      enable_dropout: bool = False,
  ) -> jax.Array:
    del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, enable_dropout
    x = self.embed(decoder_input_tokens)
    if encoder_audios is not None and self.audio_proj is not None:
      x = x + 8.0 * self.audio_proj(jnp.mean(encoder_audios, axis=1, keepdims=True))
    return self.head(x)


def _make_cfg(**overrides):
  """Builds a minimal MaxText config namespace for unit testing."""
  base = {
      "init_weights_seed": 0,
      "mesh_axes": ("data",),
      "hf_access_token": "",
      "tokenizer_path": "",
      "model_name": "qwen3-0.6b",
      "load_parameters_path": "",
      "scan_layers": False,
      "use_multimodal": False,
      "use_audio": False,
      "use_mrope": False,
      "global_batch_size_to_train_on": 1,
      "max_target_length": 8,
      "vocab_size": 32,
      "dtype": "float32",
      "hf_lora_adapter_path": "",
  }
  base.update(overrides)
  return types.SimpleNamespace(**base)


def _make_args(**overrides):
  """Builds a minimal `forward_pass_logit_checker` CLI args namespace."""
  base = {
      "hf_model_path": "",
      "trust_remote_code": True,
      "golden_logits_path": "",
      "output_logits_path": "",
      "gcs_output_logits_path": "",
      "run_hf_model": False,
      "reference_model": "",
      "token_size": None,
      "skip_first_token": False,
      "atol": None,
      "rtol": 1e-5,
      "max_kl_div": 1e-4,
      "clip_logits_epsilon": None,
  }
  base.update(overrides)
  return types.SimpleNamespace(**base)


class ForwardPassLogitCheckerTest(unittest.TestCase):
  """Unit tests for shared forward_pass_logit_checker helpers and bug regressions."""

  def setUp(self):
    super().setUp()
    self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="fplc_test_")  # pylint: disable=consider-using-with
    self.tmp_dir = pathlib.Path(self.tmp_dir_obj.name)

  def tearDown(self):
    self.tmp_dir_obj.cleanup()
    super().tearDown()

  def test_per_token_kl_float64_129280_vocab_precision_and_negative_control(self) -> None:
    """Validates float64 per_token_kl_2d against scipy across vocab=129,280 plus 1e-6/1.5e-3 negative controls."""
    vocab_size = 129280
    rng = np.random.default_rng(20261026)
    row0 = rng.normal(loc=9.55, scale=0.65, size=(vocab_size,)).astype(np.float32)
    row0[0] = np.float32(13.1)
    row1 = np.full((vocab_size,), 1.33, dtype=np.float32)
    row1[0] = np.float32(13.1)
    row2 = rng.normal(loc=9.55, scale=0.65, size=(vocab_size,)).astype(np.float32)
    row2[0] = np.float32(13.1)
    golden = np.stack([row0, row1, row2], axis=0)

    delta0 = 8.0e-5
    train = golden.copy()
    train[0, 1:] = (golden[0, 1:].astype(np.float64) + delta0).astype(np.float32)
    train[1, 1:] = (golden[1, 1:].astype(np.float64) - delta0).astype(np.float32)
    train[2, 1:] = (golden[2, 1:].astype(np.float64) - 0.5 * delta0).astype(np.float32)

    theoretical_kl_bound = 0.5 * (8.5e-5) ** 2 + 1e-13
    g64 = golden.astype(np.float64)
    t64 = train.astype(np.float64)
    g_shift = g64 - np.max(g64, axis=-1, keepdims=True)
    t_shift = t64 - np.max(t64, axis=-1, keepdims=True)
    p_g64 = np.exp(g_shift - np.log(np.sum(np.exp(g_shift), axis=-1, keepdims=True)))
    p_t64 = np.exp(t_shift - np.log(np.sum(np.exp(t_shift), axis=-1, keepdims=True)))
    kl_scipy = np.maximum(np.sum(scipy.special.kl_div(p_g64, p_t64), axis=-1, dtype=np.float64), 0.0)

    kl_fplc = forward_pass_logit_checker.per_token_kl_2d(golden, train)
    self.assertEqual(kl_fplc.dtype, np.float64)
    self.assertLess(float(np.max(np.abs(kl_fplc - kl_scipy))), 1e-14)
    self.assertGreaterEqual(float(np.min(kl_fplc)), 0.0)
    self.assertLessEqual(float(np.max(kl_fplc)), theoretical_kl_bound)
    self.assertLess(float(np.max(kl_fplc)), 2.0e-7)

    kl_clipped = forward_pass_logit_checker.per_token_kl_2d(golden, train, clip_logits_epsilon=1e-12)
    self.assertGreaterEqual(float(np.min(kl_clipped)), 0.0)
    self.assertLessEqual(float(np.max(kl_clipped)), theoretical_kl_bound)

    p0_row1 = float(p_g64[1, 0])
    train_bad_1e6 = golden.copy()
    train_bad_1e6[1, 0] = np.float32(float(golden[1, 0]) + 2.828e-3)
    eff_delta_1e6 = float(train_bad_1e6[1, 0]) - float(golden[1, 0])
    expected_kl_1e6 = 0.5 * p0_row1 * (1.0 - p0_row1) * (eff_delta_1e6**2)
    kl_bad_1e6 = float(np.max(forward_pass_logit_checker.per_token_kl_2d(golden, train_bad_1e6)))
    self.assertGreaterEqual(kl_bad_1e6, 0.5e-6)
    self.assertLessEqual(kl_bad_1e6, 1.5e-6)
    self.assertAlmostEqual(kl_bad_1e6, expected_kl_1e6, delta=5e-9)

    train_bad_15e4 = golden.copy()
    train_bad_15e4[1, 0] = np.float32(float(golden[1, 0]) + 1.5e-3)
    self.assertGreater(float(np.max(forward_pass_logit_checker.per_token_kl_2d(golden, train_bad_15e4))), 2.0e-7)

  def test_nonfinite_logits_kl_produces_nan_and_fails_max_kl_gate(self) -> None:
    """Negative control: NaN/+Inf/-Inf golden or model rows produce NaN KL and fail max_kl_div."""
    rng = np.random.default_rng(123)
    finite_ref = rng.standard_normal((3, 16)).astype(np.float32)
    finite_mod = finite_ref.copy()
    finite_mod[0, 1] += 0.25
    exp_kl = forward_pass_logit_checker.per_token_kl_2d(finite_ref, finite_mod)
    exp_kl_clip = forward_pass_logit_checker.per_token_kl_2d(finite_ref, finite_mod, clip_logits_epsilon=1e-6)

    for bad_label, bad_ref, bad_mod in (
        ("nan_golden", np.where(np.arange(3)[:, None] == 1, np.nan, finite_ref), finite_mod),
        ("pos_inf_golden", np.where(np.arange(3)[:, None] == 1, np.inf, finite_ref), finite_mod),
        ("neg_inf_golden", np.where(np.arange(3)[:, None] == 1, -np.inf, finite_ref), finite_mod),
        ("nan_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.nan, finite_mod)),
        ("pos_inf_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.inf, finite_mod)),
    ):
      bad_row = 1 if "golden" in bad_label else 2
      for clip_eps in (None, 1e-6):
        kl_2d = forward_pass_logit_checker.per_token_kl_2d(bad_ref, bad_mod, clip_logits_epsilon=clip_eps)
        self.assertTrue(np.isnan(kl_2d[bad_row]), msg=f"{bad_label} clip={clip_eps}: {kl_2d}")
        ref_exp = exp_kl_clip if clip_eps is not None else exp_kl
        for row_i in range(3):
          if row_i != bad_row:
            self.assertEqual(kl_2d[row_i], ref_exp[row_i])

    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    cfg = _make_cfg(vocab_size=16)
    for bad_name, bad_gold, bad_mod_arr in (
        ("nan_golden", np.where(np.arange(3)[:, None] == 1, np.nan, finite_ref), finite_mod),
        ("pos_inf_golden", np.where(np.arange(3)[:, None] == 1, np.inf, finite_ref), finite_mod),
        ("nan_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.nan, finite_mod)),
    ):
      with self.subTest(entrypoint=bad_name):
        pkl_path = self.tmp_dir / f"nonfinite_{bad_name}.pkl"
        with open(pkl_path, "wb") as fp:
          pickle.dump([{"prompt": bad_name, "tokens": [1, 2, 3], "logits": bad_gold}], fp)
        run_model = _FixedLogitsModel(np.broadcast_to(bad_mod_arr[None, :, :], (1, 3, 16)).copy())
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
        ):
          with self.assertRaisesRegex(AssertionError, "forward logit samples failed gates"):
            forward_pass_logit_checker.main(
                cfg, _make_args(golden_logits_path=str(pkl_path), max_kl_div=0.05), preloaded_model=run_model
            )

  def test_bare_output_logits_path_writes_in_temp_cwd(self) -> None:
    """Verifies --output_logits_path with a bare filename writes into cwd and rejects mismatched logits."""
    model = _TinyEmbedModel(vocab_size=32, d_model=8, rngs=nnx.Rngs(3))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    gold_logits = np.asarray(model(decoder_input_tokens=ids), dtype=np.float32)[0]
    pkl_path = self.tmp_dir / "bare_golden.pkl"
    with open(pkl_path, "wb") as fp:
      pickle.dump([{"prompt": "bare_test", "tokens": [1, 2, 3, 4], "logits": gold_logits}], fp)
    bad_pkl_path = self.tmp_dir / "bare_golden_bad.pkl"
    with open(bad_pkl_path, "wb") as fp:
      pickle.dump([{"prompt": "bare_bad", "tokens": [1, 2, 3, 4], "logits": gold_logits[:, ::-1] + 2.0}], fp)

    cfg = _make_cfg(max_target_length=4, vocab_size=32)
    args = _make_args(golden_logits_path=str(pkl_path), output_logits_path="bare_golden_out.jsonl", atol=1e-4, rtol=1e-4)

    class _FakeTok:
      """Minimal offline tokenizer stub."""

      eos_token = "<eos>"
      pad_token = "<pad>"

      def __call__(self, text, *, return_tensors="pt", padding=True, max_length=8, truncation=True):
        del text, return_tensors, padding, max_length, truncation
        return {"input_ids": np.asarray([[1, 2, 3, 4]], dtype=np.int32)}

      def decode(self, tok_id: int) -> str:
        return f"tok_{int(tok_id)}"

    class _FakeHF:
      """Minimal reference-model stub emitting golden-matching logits."""

      def __call__(self, **inputs):
        seq_n = np.asarray(inputs["input_ids"]).shape[1]
        return types.SimpleNamespace(
            logits=_NumpyTensorStub(np.broadcast_to(gold_logits[None, :seq_n, :], (1, seq_n, 32)).copy())
        )

    fake_torch, fake_f = _make_fake_torch_and_f()
    with tempfile.TemporaryDirectory(prefix="bare_cwd_") as cwd_dir:
      old_cwd = os.getcwd()
      try:
        os.chdir(cwd_dir)
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
        ):
          res = forward_pass_logit_checker.main(cfg, args, preloaded_model=model)
          self.assertTrue(res["passed"])
          self.assertTrue((pathlib.Path(cwd_dir) / "bare_golden_out.jsonl").is_file())
          with self.assertRaisesRegex(AssertionError, "forward logit samples failed gates"):
            forward_pass_logit_checker.main(
                cfg, _make_args(golden_logits_path=str(bad_pkl_path), atol=1e-4, rtol=1e-4), preloaded_model=model
            )

        hf_dir = self.tmp_dir / "bare_hf_dir"
        hf_dir.mkdir(parents=True, exist_ok=True)
        hf_args = _make_args(run_hf_model=True, hf_model_path=str(hf_dir), output_logits_path="bare_hf_out.jsonl")
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker, "torch", fake_torch),
            mock.patch.object(forward_pass_logit_checker, "F", fake_f),
            mock.patch.object(
                forward_pass_logit_checker,
                "convert_jax_weight_to_torch",
                side_effect=lambda arr: _NumpyTensorStub(np.asarray(arr, dtype=np.float32)),
            ),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=_FakeTok()),
            mock.patch.object(
                forward_pass_logit_checker,
                "AutoModelForCausalLM",
                types.SimpleNamespace(from_pretrained=mock.Mock(return_value=_FakeHF())),
            ),
        ):
          forward_pass_logit_checker.main(cfg, hf_args, preloaded_model=model)
          self.assertTrue((pathlib.Path(cwd_dir) / "bare_hf_out.jsonl").is_file())
      finally:
        os.chdir(old_cwd)

  def test_main_run_hf_model_initializes_model_and_eval_step_nnx(self) -> None:
    """Verifies --run_hf_model=true initializes model and eval_step_nnx without UnboundLocalError (torch-free)."""
    tiny_nnx_model = _TinyEmbedModel(vocab_size=32, d_model=16, rngs=nnx.Rngs(11))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))

    class _FakeTokenizer:
      """Deterministic word-length tokenizer stub."""

      eos_token = "<eos>"
      pad_token = "<pad>"

      def __call__(self, text: str, *, return_tensors="pt", padding=True, max_length=16, truncation=True):
        del return_tensors, padding, truncation
        toks = [((ord(ch) % 28) + 2) for ch in text.split()[:max_length] for ch in ch[:1]][:max_length] or [2, 3, 4]
        return {"input_ids": np.asarray([toks], dtype=np.int32)}

      def decode(self, tok_id: int) -> str:
        return f"tok_{int(tok_id)}"

    logit_perturbation = {"offset": 0.0}

    class _FakeHFModel:
      """HF model stub emitting exact or perturbed logits."""

      def __call__(self, **inputs):
        ids_np = np.asarray(inputs["input_ids"], dtype=np.int32)
        logits_np = np.asarray(tiny_nnx_model(decoder_input_tokens=jnp.asarray(ids_np)), dtype=np.float32)
        if logit_perturbation["offset"] != 0.0:
          logits_np = logits_np[:, :, ::-1] + logit_perturbation["offset"]
        return types.SimpleNamespace(logits=_NumpyTensorStub(logits_np))

    fake_torch, fake_f = _make_fake_torch_and_f()
    hf_dir = self.tmp_dir / "fake_hf_dir"
    hf_dir.mkdir(parents=True, exist_ok=True)
    out_logits_file = self.tmp_dir / "out" / "run_hf_logits.jsonl"
    cfg = _make_cfg(
        max_target_length=16,
        lora=types.SimpleNamespace(enable_lora=True, lora_restore_path="/tmp/fake_lora"),
    )
    test_args = _make_args(
        hf_model_path=str(hf_dir),
        output_logits_path=str(out_logits_file),
        run_hf_model=True,
        max_kl_div=1e-5,
    )

    with (
        mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
        mock.patch.object(forward_pass_logit_checker, "torch", fake_torch),
        mock.patch.object(forward_pass_logit_checker, "F", fake_f),
        mock.patch.object(
            forward_pass_logit_checker,
            "convert_jax_weight_to_torch",
            side_effect=lambda arr: _NumpyTensorStub(np.asarray(arr, dtype=np.float32)),
        ),
        mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=_FakeTokenizer()),
        mock.patch.object(
            forward_pass_logit_checker,
            "AutoModelForCausalLM",
            types.SimpleNamespace(from_pretrained=mock.Mock(return_value=_FakeHFModel())),
        ),
        mock.patch.object(
            forward_pass_logit_checker.model_creation_utils, "from_pretrained", return_value=tiny_nnx_model
        ) as mock_mt_from_pretrained,
        mock.patch.object(
            forward_pass_logit_checker.lora_utils, "apply_lora_to_model", side_effect=lambda model, mesh, config: model
        ) as mock_apply_lora,
        mock.patch.object(forward_pass_logit_checker.lora_utils, "restore_lora_from_path") as mock_restore_lora,
    ):
      with self.assertRaisesRegex(ValueError, "run_hf_model requires hf_model_path"):
        forward_pass_logit_checker.main(cfg, _make_args(run_hf_model=True, hf_model_path=""), preloaded_model=None)
      with self.assertRaisesRegex(ValueError, "--run_hf_model=true requires --max_kl_div"):
        forward_pass_logit_checker.main(
            cfg, _make_args(run_hf_model=True, hf_model_path=str(hf_dir), max_kl_div=None), preloaded_model=None
        )
      mock_mt_from_pretrained.assert_not_called()

      self.assertIsNone(forward_pass_logit_checker.main(cfg, test_args, preloaded_model=None))
      mock_mt_from_pretrained.assert_called_once()
      self.assertEqual(mock_mt_from_pretrained.call_args.kwargs["model_mode"], MODEL_MODE_TRAIN)
      mock_apply_lora.assert_called_once()
      mock_restore_lora.assert_called_once()
      with jsonlines.open(out_logits_file, "r") as reader:
        saved_batches = list(reader)
      self.assertEqual(len(saved_batches), 1)
      self.assertEqual(len(saved_batches[0]), 4)

      mock_mt_from_pretrained.reset_mock()
      no_save_args = _make_args(hf_model_path=str(hf_dir), run_hf_model=True, max_kl_div=1e-5)
      self.assertIsNone(forward_pass_logit_checker.main(cfg, no_save_args, preloaded_model=tiny_nnx_model))
      mock_mt_from_pretrained.assert_not_called()

      logit_perturbation["offset"] = 3.0
      with self.assertRaisesRegex(AssertionError, "KL divergence values .* exceed the threshold"):
        forward_pass_logit_checker.main(cfg, no_save_args, preloaded_model=tiny_nnx_model)

  def test_make_eval_step_nnx_and_get_data_audio_image_coexistence(self) -> None:
    """Verifies encoder_audios wiring, Gemma3/4 image loading, and audio+image coexistence in fplc."""
    audio_model = _TinyEmbedModel(vocab_size=32, d_model=16, n_mels=8, rngs=nnx.Rngs(7))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    mesh = jax.sharding.Mesh(single_dev, ("data",))
    ids = jnp.array([[2, 4, 6, 8, 10, 0, 0, 0]], dtype=jnp.int32)
    pos = jnp.arange(8, dtype=jnp.int32)[None, :]
    seg = jnp.array([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=jnp.int32)
    raw_audio = np.linspace(0.5, 2.5, num=1 * 12 * 8, dtype=np.float32).reshape((1, 12, 8))
    eager_with_audio = np.asarray(
        audio_model(
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            encoder_audios=jnp.asarray(raw_audio),
        ),
        dtype=np.float32,
    )
    eager_without_audio = np.asarray(
        audio_model(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg, encoder_audios=None),
        dtype=np.float32,
    )
    self.assertGreater(float(np.max(np.abs(eager_with_audio - eager_without_audio))), 1.0)

    pkl_path = self.tmp_dir / "audio_golden.pkl"
    with open(pkl_path, "wb") as f:
      pickle.dump(
          [
              {
                  "prompt": "audio_sample",
                  "tokens": [2, 4, 6, 8, 10],
                  "logits": eager_with_audio[0, :5, :],
                  "audio_values": raw_audio,
              }
          ],
          f,
      )
    bad_pkl_path = self.tmp_dir / "audio_golden_perturbed.pkl"
    with open(bad_pkl_path, "wb") as f:
      pickle.dump(
          [
              {
                  "prompt": "audio_bad",
                  "tokens": [2, 4, 6, 8, 10],
                  "logits": eager_with_audio[0, :5, :],
                  "audio_values": -raw_audio,
              }
          ],
          f,
      )

    with (
        mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
        mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
    ):
      for use_mm in (False, True):
        cfg = _make_cfg(model_name="ming-3.0-audio-tiny", use_multimodal=use_mm, use_audio=True)
        summary = forward_pass_logit_checker.main(
            cfg,
            _make_args(golden_logits_path=str(pkl_path), atol=1e-5, rtol=1e-5, max_kl_div=1e-6),
            preloaded_model=audio_model,
        )
        self.assertTrue(summary["passed"])
        self.assertLess(summary["max_kl"], 1e-6)
      with self.assertRaisesRegex(AssertionError, "forward logit samples failed gates"):
        forward_pass_logit_checker.main(
            _make_cfg(model_name="ming-3.0-audio-tiny", use_multimodal=True, use_audio=True),
            _make_args(golden_logits_path=str(bad_pkl_path), atol=1e-5, rtol=1e-5, max_kl_div=1e-6),
            preloaded_model=audio_model,
        )

    eval_step, nnx_state = forward_pass_logit_checker.make_eval_step_nnx(audio_model, mesh)
    np.testing.assert_allclose(
        np.asarray(eval_step(nnx_state, ids, pos, seg, None, None, jnp.asarray(raw_audio))),
        eager_with_audio,
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(np.asarray(eval_step(nnx_state, ids, pos, seg)), eager_without_audio, atol=1e-6, rtol=1e-6)

    for model_name in ("gemma3-4b", "gemma4-26b"):
      cfg = pyconfig.initialize(
          [
              "",
              _BASE_CONFIG_YML,
              f"model_name={model_name}",
              "use_multimodal=true",
              "global_batch_size_to_train_on=2",
              "max_target_length=64",
              "skip_jax_distributed_system=true",
          ]
      )
      img_sz = cfg.image_size_for_vit
      h, w = (img_sz, img_sz) if isinstance(img_sz, int) else img_sz
      p_sz = cfg.patch_size_for_vit
      golden_3d = {
          "tokens": np.arange(8, dtype=np.int32),
          "logits": np.zeros((8, 16), dtype=np.float32),
          "prompt": "test",
          "pixel_values": np.ones((3, h, w), dtype=np.float32),
      }
      expected_batch = int(cfg.global_batch_size_to_train_on)
      _, _, _, _, _, px3, au3 = forward_pass_logit_checker.get_data(golden_3d, cfg)
      self.assertIsNone(au3)
      self.assertEqual(px3.shape, (expected_batch, h, w, 3))
      if model_name == "gemma4-26b":
        golden_2d = {
            "tokens": np.arange(8, dtype=np.int32),
            "logits": np.zeros((8, 16), dtype=np.float32),
            "prompt": "test",
            "pixel_values": np.ones(((h // p_sz) * (w // p_sz), p_sz * p_sz * 3), dtype=np.float32),
        }
        _, _, _, _, _, px2, _ = forward_pass_logit_checker.get_data(golden_2d, cfg)
        self.assertEqual(px2.shape, (expected_batch, h, w, 3))

    with self.assertRaisesRegex(AssertionError, "no image found in golden data while use_multimodal=True"):
      forward_pass_logit_checker.get_data(
          {"prompt": "x", "tokens": [1, 2], "logits": np.zeros((2, 8), dtype=np.float32)},
          _make_cfg(model_name="gemma3-4b", use_multimodal=True, use_audio=False, global_batch_size_to_train_on=2),
      )

    cfg_both = _make_cfg(
        model_name="deepseek4.1-flash-mini",
        global_batch_size_to_train_on=2,
        max_target_length=16,
        use_audio=True,
        use_multimodal=True,
    )
    golden_both = {
        "tokens": np.arange(4, dtype=np.int32),
        "logits": np.zeros((4, 8), dtype=np.float32),
        "prompt": "both",
        "audio_values": np.ones((1, 5, 80), dtype=np.float32),
        "pixel_values": np.ones((1, 4, 588), dtype=np.float32),
    }
    _, _, _, _, _, px_both, au_both = forward_pass_logit_checker.get_data(golden_both, cfg_both)
    self.assertEqual(px_both.shape, (2, 1, 4, 588))
    self.assertEqual(au_both.shape, (2, 5, 80))

  def test_run_checker_exit_42_and_transient_error_propagation(self) -> None:
    """Verifies run_checker maps deterministic gate/code errors to exit 42 and re-raises OSError."""
    cfg = types.SimpleNamespace()
    test_args = types.SimpleNamespace()
    with mock.patch.object(forward_pass_logit_checker, "main", side_effect=OSError("transient GCS timeout")):
      with self.assertRaisesRegex(OSError, "transient GCS timeout"):
        forward_pass_logit_checker.run_checker(cfg, test_args)

    for exc in (
        AssertionError("KL divergence values [0.5] exceed the threshold 0.01"),
        AssertionError("forward logit samples failed gates"),
        forward_pass_logit_checker.DeterministicGateError("gate failed"),
        TypeError("unhashable type"),
    ):
      with self.subTest(exc=type(exc).__name__):
        with mock.patch.object(forward_pass_logit_checker, "main", side_effect=exc):
          with self.assertRaises(SystemExit) as cm:
            forward_pass_logit_checker.run_checker(cfg, test_args)
          self.assertEqual(cm.exception.code, forward_pass_logit_checker.EXIT_DETERMINISTIC_GATE_FAIL)

    with mock.patch.object(forward_pass_logit_checker, "main", side_effect=AssertionError("unrelated assert")):
      with self.assertRaisesRegex(AssertionError, "unrelated assert"):
        forward_pass_logit_checker.run_checker(cfg, test_args)

  def test_make_eval_step_nnx_causal_lm_dispatch(self) -> None:
    """Verifies make_eval_step_nnx unwraps CausalLMOutput.logits, forwards extras, and rejects None logits."""

    class _TinyCausalLM(CausalLM):
      """Minimal CausalLM rejecting legacy decoder_input_tokens/enable_dropout kwargs."""

      def __init__(self, vocab_size: int = 32, d_model: int = 8, *, rngs: nnx.Rngs, return_none_logits: bool = False):
        self.embed = nnx.Embed(vocab_size, d_model, rngs=rngs)
        self.head = nnx.Linear(d_model, vocab_size, use_bias=False, rngs=rngs)
        self.return_none_logits = return_none_logits

      def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
        return self.head(hidden_states)

      def __call__(
          self,
          inputs: jax.Array,
          positions: jax.Array | None = None,
          segment_ids: jax.Array | None = None,
          *,
          targets: jax.Array | None = None,
          weights: jax.Array | None = None,
          extras=None,
          return_logits: bool = True,
          deterministic: bool = True,
      ) -> CausalLMOutput:
        del positions, segment_ids, targets, weights, deterministic
        h = self.embed(inputs)
        if extras is not None and "images" in extras:
          h = h + jnp.mean(extras["images"], axis=(1, 2, 3), keepdims=False)[:, None, None]
        logits = None if (not return_logits or self.return_none_logits) else self.apply_output_head(h)
        return CausalLMOutput(logits=logits, hidden_states=h)

    causal_model = _TinyCausalLM(rngs=nnx.Rngs(5))
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,)), ("data",))
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    pos = jnp.arange(4, dtype=jnp.int32)[None, :]
    seg = jnp.ones((1, 4), dtype=jnp.int32)
    eval_step, nnx_state = forward_pass_logit_checker.make_eval_step_nnx(causal_model, mesh)
    np.testing.assert_allclose(
        np.asarray(eval_step(nnx_state, ids, pos, seg)), np.asarray(causal_model(ids, pos, seg).logits), atol=1e-6
    )

    fake_images = jnp.ones((1, 2, 2, 3), dtype=jnp.float32) * 0.5
    np.testing.assert_allclose(
        np.asarray(eval_step(nnx_state, ids, pos, seg, fake_images)),
        np.asarray(causal_model(ids, pos, seg, extras={"images": fake_images}).logits),
        atol=1e-6,
    )

    none_eval_step, none_state = forward_pass_logit_checker.make_eval_step_nnx(
        _TinyCausalLM(rngs=nnx.Rngs(5), return_none_logits=True), mesh
    )
    with self.assertRaisesRegex(ValueError, "returned None logits"):
      none_eval_step(none_state, ids, pos, seg)


if __name__ == "__main__":
  unittest.main()
