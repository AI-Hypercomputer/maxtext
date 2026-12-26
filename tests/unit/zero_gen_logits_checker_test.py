# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for zero_gen_logits_checker."""

import os
import types
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from tests.utils import zero_gen_logits_checker as checker
import numpy as np
import pytest


@pytest.mark.cpu_only
class ZeroGenLogitsCheckerTest(parameterized.TestCase):
  """Concise test suite for zero_gen_logits_checker core metrics, I/O, and runners."""

  def test_routing_and_indexer_block_parity(self):
    routing_jax = np.array([[[0, 1], [2, 3]], [[4, 5], [6, 7]]])
    self.assertTrue(checker.check_routing_parity(routing_jax, routing_jax.copy())["passed"])
    routing_hf = routing_jax.copy()
    routing_hf[1, 0, 1] = 99
    self.assertEqual(checker.check_routing_parity(routing_jax, routing_hf)["num_mismatches"], 1)
    jax_blocks, hf_perm = np.array([[[10, 20, 30], [40, 50, 60]]]), np.array([[[30, 10, 20], [60, 50, 40]]])
    self.assertTrue(checker.check_indexer_block_parity(jax_blocks, hf_perm)["passed"])
    hf_perm[0, 1, 0] = 999
    self.assertFalse(checker.check_indexer_block_parity(jax_blocks, hf_perm)["passed"])
    with self.assertRaises(ValueError):
      checker.check_indexer_block_parity(np.array([1, 2]), np.array([1, 2]))

  def test_logits_parity_and_dynamic_threshold(self):
    for sl, exp in ((512, 0.01), (2048, 0.02), (8192, 0.04)):
      self.assertEqual(checker.get_dynamic_threshold(0.01, sl), exp)
    np.random.seed(0)
    logits = np.random.randn(2, 512, 32)
    self.assertTrue(checker.check_logits_parity(logits, logits.copy())["passed"])
    corrupt, mask = logits.copy(), np.zeros((2, 512), dtype=bool)
    corrupt[:, 200:, :] += 5.0
    mask[:, :100] = True
    self.assertTrue(checker.check_logits_parity(logits, corrupt, mask=mask)["passed"])
    logits_a, logits_b = np.ones((1, 512, 10), dtype=np.float64), np.ones((1, 512, 10), dtype=np.float64)
    logits_b[0, 0, :] = -1.0
    self.assertFalse(checker.check_logits_parity(logits_a, logits_b)["passed"])
    loose = {"base_max_abs_err": 4.0, "base_kl_tol": 1.0, "min_cosine_sim": -1.0}
    self.assertTrue(checker.check_logits_parity(logits_a, logits_b, **loose)["passed"])
    long_logits = np.random.randn(1, 2048, 8)
    inferred = checker.check_logits_parity(long_logits, long_logits.copy())
    self.assertEqual((inferred["max_abs_tol"], inferred["kl_tol"]), (0.02, 2e-4))
    self.assertEqual(checker.check_logits_parity(long_logits, long_logits.copy(), base_seq_len=2048)["max_abs_tol"], 0.01)
    prefix_mask = np.arange(2048)[None, :] < 100  # Padded golden: only the first 100 positions are compared.
    self.assertEqual(checker.check_logits_parity(long_logits, long_logits.copy(), mask=prefix_mask)["max_abs_tol"], 0.01)
    with self.assertRaises(ValueError):
      checker.check_logits_parity(np.zeros((2, 10)), np.zeros((2, 12)))

  def test_masked_ce_loss_and_tinymmlu_delta(self):
    tokens, logits = np.array([[1, 3, 5, 7, 2, 4]], dtype=np.int64), np.zeros((1, 6, 10), dtype=np.float64)
    for i in range(5):
      logits[0, i, tokens[0, i + 1]] = 20.0
    self.assertLess(checker.compute_masked_ce_loss(logits, tokens, shift=True), 1e-4)
    self.assertGreater(checker.compute_masked_ce_loss(logits, tokens, shift=False), 10.0)
    logits_inf = np.zeros((1, 3, 10), dtype=np.float64)
    logits_inf[0, 2, :] = np.inf
    loss = checker.compute_masked_ce_loss(logits_inf, np.array([[1, 2, -100]]), np.array([[True, True, False]]), False)
    self.assertTrue(np.isfinite(loss))
    with self.assertRaises(ValueError):
      checker.compute_masked_ce_loss(np.zeros((1, 2, 10)), np.array([[1, 99]]), shift=False)
    rng = np.random.default_rng(0)
    logits_jax = rng.standard_normal((2, 16, 10))
    targets = rng.integers(0, 10, size=(2, 16))
    self.assertTrue(checker.check_tinymmlu_loss_delta(logits_jax, logits_jax + 1e-6, targets)["passed"])
    corrupt_logits = logits_jax.copy()
    corrupt_logits[np.arange(2)[:, None], np.arange(15), targets[:, 1:]] -= 0.5
    self.assertFalse(checker.check_tinymmlu_loss_delta(logits_jax, corrupt_logits, targets)["passed"])

  def test_golden_npz_roundtrip_and_prefill_runners(self):
    npz_path = os.path.join(self.create_tempdir().full_path, "test_golden.npz")
    tokens, logits = np.array([[1, 2, 3, 4]], dtype=np.int64), np.ones((1, 4, 10), dtype=np.float32)
    for i in range(3):
      logits[0, i, tokens[0, i + 1]] = 5.0
    routing = np.array([[[[0, 1], [1, 2], [2, 3], [3, 4]]]], dtype=np.int32)
    blocks = np.array([[[[1, 2], [2, 3], [3, 4], [4, 5]]]], dtype=np.int32)
    mask, mean_var = np.array([[True, True, True, False]]), {"post_attn_proj": np.array([0.12, 0.45])}
    checker.save_golden_npz(npz_path, tokens, logits, routing, blocks, mask, mean_var, 512, "float32")
    loaded = checker.load_golden_npz(npz_path)
    for k, exp in (("tokens", tokens), ("logits", logits), ("routing_indices", routing), ("target_mask", mask)):
      np.testing.assert_array_equal(loaded[k], exp)
    self.assertEqual((loaded["meta"]["seq_len"], loaded["meta"]["dtype"]), (512, "float32"))

    def fake_model(_, return_aux=False):
      return (logits, [{"router_indices": routing[0], "selected_block_indices": blocks[0]}]) if return_aux else logits

    self.assertTrue(checker.run_prefill_logits_check(fake_model, npz_path, tokens)["passed"])
    self.assertTrue(checker.run_tinymmlu_check(fake_model, npz_path, tokens)["passed"])
    for mode, m in (("prefill_logits", fake_model), ("tinymmlu", fake_model), ("holdout_ce", lambda _: logits * 2.0)):
      self.assertEqual(checker.main([f"--mode={mode}", f"--golden_tensor_path={npz_path}"], model=m), 0)

    def shifted_model(_):
      return logits + 1e-3

    shifted_args = ["--mode=tier1b_logits", f"--golden_tensor_path={npz_path}"]
    self.assertEqual(checker.main(shifted_args, model=shifted_model), 0)
    self.assertEqual(checker.main([*shifted_args, "--base_max_abs_err=1e-4"], model=shifted_model), 1)
    args, mt_args = checker.build_arg_parser().parse_known_args([*shifted_args, "model_name=foo", "dtype=float32"])
    self.assertEqual((args.base_kl_tol, args.base_seq_len, mt_args), (1e-4, 512, ["model_name=foo", "dtype=float32"]))
    for bad_args in (["--mode=invalid", f"--golden_tensor_path={npz_path}"], ["--mode=tinymmlu"]):
      with self.assertRaises(SystemExit):
        checker.main(bad_args, model=fake_model)

  def test_causal_lm_dispatch_and_none_logits_rejection(self):
    tokens, logits = np.array([[1, 2, 3, 4]], dtype=np.int64), np.ones((1, 4, 10), dtype=np.float32)
    routing = np.array([[[[0, 1], [1, 2], [2, 3], [3, 4]]]], dtype=np.int32)
    blocks = np.array([[[[1, 2], [2, 3], [3, 4], [4, 5]]]], dtype=np.int32)

    class _BaseStubCausalLM(CausalLM):
      """Minimal `CausalLM` stub shared across checker dispatch variants."""

      def __init__(self, *, return_none_logits: bool = False):
        self.proj = nnx.Param(jnp.zeros((1,), dtype=jnp.float32))
        self.return_none_logits = return_none_logits

      def apply_output_head(self, hidden_states: jax.Array) -> jax.Array:
        return hidden_states

      def __call__(
          self,
          inputs,
          positions=None,
          segment_ids=None,
          *,
          targets=None,
          weights=None,
          extras=None,
          return_logits=True,
          deterministic=True,
      ) -> CausalLMOutput:
        del inputs, positions, segment_ids, targets, weights, extras, deterministic
        out_logits = None if (not return_logits or self.return_none_logits) else jnp.asarray(logits)
        return CausalLMOutput(logits=out_logits)

    class _DetailsCausalLM(_BaseStubCausalLM):
      """Exposes `forward_with_details(..., return_aux=...)` like `Qwen3_8FlashNextModel`."""

      def forward_with_details(self, inputs: jax.Array, *, return_aux: bool = False):
        del inputs
        out_logits = None if self.return_none_logits else jnp.asarray(logits)
        if return_aux:
          return out_logits, [{"router_indices": routing[0], "selected_block_indices": blocks[0]}]
        return out_logits

    class _AuxObjCausalLM(_BaseStubCausalLM):
      """Exposes `forward_with_aux` returning an object like `Glm5Model`."""

      def forward_with_aux(self, inputs: jax.Array, *, return_aux: bool = False):
        del inputs
        aux = {"layer_aux": [{"router_indices": routing[0], "selected_block_indices": blocks[0]}]} if return_aux else {}
        return types.SimpleNamespace(logits=jnp.asarray(logits), aux=aux)

    class _TopKDetailsCausalLM(_BaseStubCausalLM):
      """Exposes `forward_with_details(inputs)` and `top_k_indices` like `GraniteMoeModel`."""

      def forward_with_details(self, inputs: jax.Array):
        del inputs
        return types.SimpleNamespace(logits=jnp.asarray(logits), aux={}, top_k_indices=jnp.asarray(routing))

    npz_path = os.path.join(self.create_tempdir().full_path, "causal_golden.npz")
    checker.save_golden_npz(npz_path, tokens, logits, routing, blocks)
    for model in (_DetailsCausalLM(), _AuxObjCausalLM()):
      self.assertTrue(checker.run_prefill_logits_check(model, npz_path, tokens, require_aux=True)["passed"])
      self.assertTrue(checker.run_prefill_logits_check(model, npz_path, tokens, require_aux=False)["passed"])

    topk_out = checker.extract_model_prefill_outputs(_TopKDetailsCausalLM(), tokens, return_aux=True)
    np.testing.assert_array_equal(topk_out["logits"], logits)
    np.testing.assert_array_equal(topk_out["routing_indices"], routing)

    none_model = _DetailsCausalLM(return_none_logits=True)
    for return_aux in (False, True):
      with self.assertRaisesRegex(ValueError, "returned None logits"):
        checker.extract_model_prefill_outputs(none_model, tokens, return_aux=return_aux)

  def test_synthetic_golden_batch_and_evaluate_masked_prefill_parity(self):
    toks, segs, mask = checker.synthetic_golden_batch(
        checker.GOLDEN_BATCH_TEXT,
        vocab_size=32000,
        seq_len=64,
        pad_token_id=0,
        batch_size=2,
        target_start_fraction=0.5,
    )
    self.assertEqual(toks.shape, (2, 64))
    self.assertEqual(segs.shape, (2, 64))
    self.assertEqual(mask.shape, (2, 64))
    self.assertTrue(np.any(mask))

    np.random.seed(42)
    logits = np.random.randn(2, 64, 128).astype(np.float32)
    exp_idx = [np.zeros((2, 64, 4), dtype=np.int32)]
    dsa_idx = [np.zeros((2, 64, 2), dtype=np.int32)]
    single_logits = [logits[0], logits[1]]
    res = checker.evaluate_masked_prefill_parity(
        jax_logits=logits,
        ref_logits=logits.copy(),
        target_mask=mask,
        jax_expert_indices=exp_idx,
        ref_expert_indices=exp_idx,
        jax_dsa_indices=dsa_idx,
        ref_dsa_indices=dsa_idx,
        single_row_logits=single_logits,
        decoder_segment_ids=segs,
    )
    self.assertTrue(res["all_passed"])
    self.assertTrue(res["tier_1a_passed"])
    self.assertTrue(res["tier_1b_passed"])
    self.assertTrue(res["batch_determinism_passed"])


if __name__ == "__main__":
  absltest.main()
