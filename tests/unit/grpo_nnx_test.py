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

"""Unit tests for `grpo_loss_fn_nnx` and `compute_log_probs_nnx`."""

import re
import types
import unittest

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

pytestmark = [pytest.mark.decoupled_target]


from maxtext.common import train_state_nnx
from maxtext.experimental.rl import grpo_trainer
from maxtext.experimental.rl import grpo_utils
from maxtext.utils import maxtext_utils_nnx


class _MockTransformer(nnx.Module):
  """Tiny NNX module that responds to the kwargs `compute_log_probs_nnx` uses."""

  def __init__(self, vocab_size: int, embed_dim: int, rngs: nnx.Rngs):
    self.embed = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
    self.proj = nnx.Linear(embed_dim, vocab_size, rngs=rngs)

  def __call__(
      self,
      decoder_input_tokens,
      decoder_positions=None,
      decoder_segment_ids=None,
      enable_dropout=False,
      **kwargs,
  ):
    del decoder_positions, decoder_segment_ids, enable_dropout, kwargs
    return self.proj(self.embed(decoder_input_tokens))


def _make_grpo_config(**overrides):
  """Minimal config namespace covering every field `grpo_loss_fn_nnx` reads."""
  base = {
      "train_data_columns": "prompt",
      "num_generations": 2,
      "grpo_epsilon": 0.2,
      "grpo_beta": 0.1,
      "num_experts": 1,
      "decode_sampling_temperature": 1.0,
      "enable_dropout": False,
      "use_dpo": False,
  }
  base.update(overrides)
  return types.SimpleNamespace(**base)


def _make_grpo_batch(B=2, G=2, S=6):
  """Minimal GRPO batch: `B` prompts, `G` generations each (total `B*G`), seq length `S`."""
  total = B * G
  prompts = jnp.tile(jnp.arange(S, dtype=jnp.int32), (total, 1))
  return {
      "prompt_completions": prompts,
      "prompt_completions_position": prompts,
      "prompt_completions_segmentation": jnp.ones((total, S), dtype=jnp.int32),
      "ar_completions_segmentation": jnp.array([[0, 0, 1, 1, 1, 0]] * total, dtype=jnp.int32),
      "completions_logprobs": None,  # off-policy
  }


def _make_loader_grpo_batch(B=2, G=2, S=6):
  """`_make_grpo_batch` plus the loader fields `generate_offline_completions` passes through.

  `prompt` and `prompt_true_length` are repeated per generation (`B * G` rows). `PadOrTrimToMaxLength` also
  adds `prompt_segmentation` and `prompt_position`, which stay at prompt level (`B` rows).
  """
  data = _make_grpo_batch(B=B, G=G, S=S)
  data["prompt"] = jnp.zeros((B * G, S), dtype=jnp.int32)
  data["prompt_true_length"] = jnp.full((B * G, 1), 2, dtype=jnp.int32)
  data["prompt_segmentation"] = jnp.ones((B, S), dtype=jnp.int32)
  data["prompt_position"] = jnp.tile(jnp.arange(S, dtype=jnp.int32), (B, 1))
  return data


class TestGrpoLossFnNnx(unittest.TestCase):
  """Behavior of `grpo_loss_fn_nnx` on a synthetic policy / reference pair."""

  def setUp(self):
    self.policy = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
    # Use the same seed so the reference starts identical to the policy.
    self.reference = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
    self.config = _make_grpo_config()
    self.data = _make_grpo_batch()

  def test_aux_structure_matches_linen(self):
    """`grpo_loss_fn_nnx` returns a `LossAux` dataclass with the expected fields."""
    loss, aux = grpo_trainer.grpo_loss_fn_nnx(
        self.policy, self.config, self.data, None, None, self.reference, is_train=True
    )
    self.assertIsInstance(aux, grpo_trainer.LossAux)
    for field in (
        "total_loss",
        "avg_reward",
        "avg_reward_std",
        "avg_advantage",
        "completion_length",
        "moe_lb_loss",
        "total_weights",
    ):
      self.assertTrue(hasattr(aux, field), f"aux missing field {field}")
    self.assertTrue(jnp.isfinite(loss))

  def test_unused_dropout_rng_and_params_args_are_ignored(self):
    """`dropout_rng` and `params` are positional placeholders, so their values do not affect the loss."""
    a = grpo_trainer.grpo_loss_fn_nnx(self.policy, self.config, self.data, None, None, self.reference, is_train=True)
    b = grpo_trainer.grpo_loss_fn_nnx(
        self.policy, self.config, self.data, jax.random.key(99), {"junk": 1}, self.reference, is_train=True
    )
    np.testing.assert_allclose(np.asarray(a[0]), np.asarray(b[0]), rtol=1e-6)

  def test_identical_policy_and_reference_zero_kl(self):
    """When the policy and reference are identical, the per-token KL is zero."""
    cfg = _make_grpo_config(grpo_beta=0.5)
    _, aux = grpo_trainer.grpo_loss_fn_nnx(self.policy, cfg, self.data, None, None, self.reference, is_train=True)
    self.assertIsNotNone(aux.avg_kl)
    np.testing.assert_allclose(np.asarray(aux.avg_kl), 0.0, atol=1e-5)

  def test_grpo_beta_zero_avg_kl_is_none(self):
    cfg = _make_grpo_config(grpo_beta=0.0)
    _, aux = grpo_trainer.grpo_loss_fn_nnx(self.policy, cfg, self.data, None, None, self.reference, is_train=True)
    self.assertIsNone(aux.avg_kl)

  def test_value_and_grad_flows_only_to_policy(self):
    """`nnx.value_and_grad` over the policy yields finite grads; reference is left alone."""

    def loss_only(policy_model):
      loss, _ = grpo_trainer.grpo_loss_fn_nnx(
          policy_model, self.config, self.data, None, None, self.reference, is_train=True
      )
      return loss

    # nnx.value_and_grad returns (value, grad_state) where grad_state holds nnx.Param leaves.
    _, grads = nnx.value_and_grad(loss_only, argnums=0)(self.policy)
    leaves = jax.tree_util.tree_leaves(grads)
    self.assertGreater(len(leaves), 0)
    for leaf in leaves:
      self.assertTrue(np.all(np.isfinite(np.asarray(leaf))), "policy grad has non-finite entries")


class TestComputeLogProbsNnx(unittest.TestCase):
  """Shape contract of `compute_log_probs_nnx`."""

  def test_returns_correct_shape(self):
    config = _make_grpo_config()
    data = _make_grpo_batch()
    model = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
    log_probs, _ = grpo_utils.compute_log_probs_nnx(
        model,
        data["prompt_completions"],
        data["prompt_completions_position"],
        data["prompt_completions_segmentation"],
        data["ar_completions_segmentation"],
        config,
        is_train=False,
    )
    # Inputs are [B, S] and log_probs are [B, S - 1].
    self.assertEqual(log_probs.shape, (data["prompt_completions"].shape[0], data["prompt_completions"].shape[1] - 1))


class TestGrpoTrainStepNnxGradAccum(parameterized.TestCase):
  """Gradient accumulation on the NNX GRPO step must match a single full-batch step."""

  def _init(self, ga_steps, num_generations=2):
    """Returns `(graphdef, flat_state, config)` of a fixed-init policy/reference GRPO train state."""
    policy = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
    # Different seed from the policy so KL(policy||reference) != 0 and the step
    # produces a real (non-zero) gradient — otherwise the equivalence check is vacuous.
    reference = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(1))
    optimizer = nnx.Optimizer(policy, optax.sgd(0.1), wrt=nnx.Param)
    state = train_state_nnx.TrainStateNNX(policy, optimizer)
    state.reference_model = reference
    graphdef, flat_state = nnx.split(state)
    config = _make_grpo_config(
        gradient_accumulation_steps=ga_steps,
        gradient_clipping_threshold=0.0,
        optimizer_memory_host_offload=False,
        num_generations=num_generations,
    )
    return graphdef, flat_state, config

  def _step(self, ga_steps, data=None, num_generations=2):
    """Run one `_train_step_nnx` from a fixed init; return (loss, updated policy params)."""
    # pylint: disable=protected-access  # the test drives the internal _train_step_nnx
    graphdef, flat_state, config = self._init(ga_steps, num_generations)
    # B=2, G=2 -> 4 rows; GA=2 splits into 2 microbatches that each hold one
    # complete generation-group, so per-group advantages are unchanged and the
    # accumulated gradient must equal the full-batch gradient.
    if data is None:
      data = _make_grpo_batch(B=2, G=2, S=6)
    new_flat, metrics = grpo_trainer._train_step_nnx(graphdef, config, None, flat_state, data)
    updated = nnx.merge(graphdef, new_flat)
    params = jax.tree_util.tree_leaves(nnx.to_pure_dict(nnx.state(updated.model, nnx.Param)))
    return float(metrics["scalar"]["learning/loss"]), params

  @parameterized.named_parameters(
      ("data_fsdp", (2, 2), ("data", "fsdp")),
      ("fsdp", (4,), ("fsdp",)),
  )
  def test_batch_sharded_train_step_does_not_gather_the_batch(self, mesh_shape, mesh_axes):
    """With GA=2 and a batch-sharded GRPO batch, the compiled `_train_step_nnx` moves no input rows."""
    # pylint: disable=protected-access  # the test drives the internal _train_step_nnx
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices; set XLA_FLAGS=--xla_force_host_platform_device_count=4.")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(mesh_shape), mesh_axes)
    graphdef, flat_state, config = self._init(ga_steps=2)
    # 8 prompts x 2 generations = 16 rows: 4 rows (2 generation groups) per device, 1 group per microbatch.
    data = _make_loader_grpo_batch(B=8, G=2, S=6)
    batch_sharding = NamedSharding(mesh, PartitionSpec(mesh_axes, None))
    data = {k: None if v is None else jax.device_put(v, batch_sharding) for k, v in data.items()}
    step = jax.jit(lambda state, batch: grpo_trainer._train_step_nnx(graphdef, config, None, state, batch))
    with jax.set_mesh(mesh):
      hlo = step.lower(flat_state, data).compile().as_text()
    # Replicated params only need all-reduces of the gradients and metrics.
    self.assertIsNone(re.search(r"all-gather|all-to-all|collective-permute", hlo))

  @parameterized.named_parameters(
      ("prompts4_g4_ga2", 4, 4, 2),
      ("prompts2_g8_ga2", 2, 8, 2),
      ("prompts4_g2_ga4", 4, 2, 4),
  )
  def test_gradient_accumulation_with_loader_prompt_level_fields(self, num_prompts, num_generations, ga_steps):
    """GA runs on the loader batch, whose prompt-level fields have one row per prompt, and matches GA=1."""
    data = _make_loader_grpo_batch(B=num_prompts, G=num_generations, S=6)
    loss_full, params_full = self._step(ga_steps=1, data=data, num_generations=num_generations)
    loss_ga, params_ga = self._step(ga_steps=ga_steps, data=data, num_generations=num_generations)
    np.testing.assert_allclose(loss_ga, loss_full, rtol=1e-5, atol=1e-5)
    for pf, pg in zip(params_full, params_ga):
      np.testing.assert_allclose(np.asarray(pg), np.asarray(pf), rtol=1e-2, atol=1e-5)

  @parameterized.named_parameters(
      ("empty_prompt_fields", 0),
      ("prompt_fields_not_a_multiple_of_prompts", 6),
  )
  def test_gradient_accumulation_with_buffer_sliced_prompt_fields(self, prompt_field_rows):
    """Prompt-level fields whose row count is 0 or not a multiple of the prompt count keep the contiguous split.

    The training loop slices every leaf of the generation buffer to the batch size on its own, so prompt-level
    fields can arrive with any row count.
    """
    data = _make_loader_grpo_batch(B=4, G=2, S=6)
    data["prompt_segmentation"] = jnp.ones((prompt_field_rows, 6), dtype=jnp.int32)
    data["prompt_position"] = jnp.zeros((prompt_field_rows, 6), dtype=jnp.int32)
    loss_full, params_full = self._step(ga_steps=1, data=data)
    loss_ga, params_ga = self._step(ga_steps=2, data=data)
    np.testing.assert_allclose(loss_ga, loss_full, rtol=1e-5, atol=1e-5)
    for pf, pg in zip(params_full, params_ga):
      np.testing.assert_allclose(np.asarray(pg), np.asarray(pf), rtol=1e-2, atol=1e-5)

  def test_gradient_accumulation_matches_single_shot_with_distinct_rewards(self):
    """GA=2 over 4 prompts with distinct completion lengths (so distinct rewards) matches the full batch.

    With equal rewards every advantage is 0 and a microbatch split that mixes generation groups would go
    unnoticed. Here the length reward differs within each group, so mixing groups changes the advantages.
    Group lengths are (1, 2), (1, 3), (1, 3), (1, 2): groups {0, 1} | {2, 3} and {0, 2} | {1, 3} both put 7
    completion tokens in each microbatch, so the token-weighted accumulation equals the full-batch mean of
    per-example losses, while a row interleave would flip 6 of the 8 advantages.
    """
    data = _make_grpo_batch(B=4, G=2, S=6)
    lengths = (1, 2, 1, 3, 1, 3, 1, 2)
    data["ar_completions_segmentation"] = jnp.array([[0, 0] + [1] * n + [0] * (4 - n) for n in lengths], dtype=jnp.int32)
    loss_full, params_full = self._step(ga_steps=1, data=data)
    loss_ga, params_ga = self._step(ga_steps=2, data=data)
    np.testing.assert_allclose(loss_ga, loss_full, rtol=1e-5, atol=1e-5)
    for pf, pg in zip(params_full, params_ga):
      np.testing.assert_allclose(np.asarray(pg), np.asarray(pf), rtol=1e-2, atol=1e-5)

  def test_gradient_accumulation_matches_single_shot(self):
    loss_full, params_full = self._step(ga_steps=1)
    loss_ga, params_ga = self._step(ga_steps=2)

    # Guard against a trivial pass: the step must actually move the params.
    init = jax.tree_util.tree_leaves(
        nnx.to_pure_dict(nnx.state(_MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0)), nnx.Param))
    )
    moved = any(not np.allclose(np.asarray(p), np.asarray(i)) for p, i in zip(params_full, init))
    self.assertTrue(moved, "params did not change — test would be trivially true")

    # GA=2 must reproduce the full-batch step's loss and resulting parameters.
    np.testing.assert_allclose(loss_ga, loss_full, rtol=1e-5, atol=1e-5)
    self.assertEqual(len(params_full), len(params_ga))
    # GA reorders the per-microbatch gradient summation, so on lower-precision hardware
    # (TPU bf16 matmuls) the updated params differ from the full-batch step by
    # accumulation rounding (~1e-6 absolute); fp32/CPU matches to ~1e-10. A real GA bug
    # (wrong normalization) would be a gross mismatch, so this tolerance still catches it.
    for pf, pg in zip(params_full, params_ga):
      np.testing.assert_allclose(np.asarray(pg), np.asarray(pf), rtol=1e-2, atol=1e-5)

  def test_gradient_accumulation_rejects_indivisible_prompt_groups(self):
    """_train_step_nnx raises ValueError when prompt groups are not divisible by GA steps."""
    data = _make_grpo_batch(B=4, G=2, S=6)  # 4 prompt groups, indivisible by ga_steps=3
    with self.assertRaisesRegex(ValueError, "multiple of gradient_accumulation_steps"):
      self._step(ga_steps=3, data=data, num_generations=2)


class TestReshapeToGrpoMicrobatches(parameterized.TestCase):
  """`reshape_to_grpo_microbatches` keeps generation groups whole and the batch-sharded scan local."""

  @parameterized.named_parameters(
      ("g2_m2", 8, 2, 2),
      ("g4_m2", 8, 4, 2),
      ("g2_m3", 6, 2, 3),
      ("g4_m4", 16, 4, 4),
  )
  def test_microbatches_hold_whole_generation_groups(self, num_prompts, num_generations, num_microbatches):
    """Every microbatch is a set of whole, in-order groups and together they cover every row once."""
    rows = jnp.arange(num_prompts * num_generations)
    microbatches = np.asarray(grpo_trainer.reshape_to_grpo_microbatches(rows, num_microbatches, num_generations))
    self.assertEqual(microbatches.shape, (num_microbatches, rows.shape[0] // num_microbatches))
    groups = microbatches.reshape(num_microbatches, -1, num_generations)
    # Each group is G consecutive rows of one prompt, starting at a group boundary.
    np.testing.assert_array_equal(groups % num_generations, np.broadcast_to(np.arange(num_generations), groups.shape))
    np.testing.assert_array_equal(np.diff(groups, axis=-1), 1)
    np.testing.assert_array_equal(np.sort(microbatches.ravel()), np.asarray(rows))

  def test_prompt_level_rows_follow_their_generation_group(self):
    """With one row per prompt, prompt `j` lands in the same microbatch as its completions."""
    num_prompts, num_generations, num_microbatches = 8, 4, 2
    completions = grpo_trainer.reshape_to_grpo_microbatches(
        jnp.arange(num_prompts * num_generations), num_microbatches, num_generations
    )
    prompts = grpo_trainer.reshape_to_grpo_microbatches(jnp.arange(num_prompts), num_microbatches, 1)
    np.testing.assert_array_equal(np.asarray(completions)[:, ::num_generations] // num_generations, np.asarray(prompts))

  def test_trailing_axes_are_preserved(self):
    """Non-batch axes ride along unchanged with their rows."""
    batch = jnp.arange(8 * 3).reshape(8, 3)
    microbatches = grpo_trainer.reshape_to_grpo_microbatches(batch, 2, 2)
    row_ids = grpo_trainer.reshape_to_grpo_microbatches(jnp.arange(8), 2, 2)
    np.testing.assert_array_equal(np.asarray(microbatches), np.asarray(batch)[np.asarray(row_ids)])

  @parameterized.named_parameters(
      ("data_fsdp", (2, 2), ("data", "fsdp")),
      ("fsdp", (4,), ("fsdp",)),
  )
  def test_batch_sharded_microbatch_scan_has_no_all_gather(self, mesh_shape, mesh_axes):
    """Scanning over microbatches of a batch-sharded GRPO batch must not gather the batch."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices; set XLA_FLAGS=--xla_force_host_platform_device_count=4.")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(mesh_shape), mesh_axes)
    num_generations, num_microbatches = 2, 2
    batch = 2 * num_microbatches * num_generations * 4  # 2 prompts per microbatch per device
    tokens = jax.device_put(
        jnp.arange(batch * 8, dtype=jnp.int32).reshape(batch, 8),
        NamedSharding(mesh, PartitionSpec(mesh_axes, None)),
    )

    def scan_microbatches(x):
      """Sums each microbatch, as the GRPO step scans over `reshape_to_grpo_microbatches` output."""
      microbatches = grpo_trainer.reshape_to_grpo_microbatches(x, num_microbatches, num_generations)
      return jax.lax.scan(lambda c, mb: (c + jnp.sum(mb), None), jnp.int32(0), microbatches)[0]

    hlo = jax.jit(scan_microbatches).lower(tokens).compile().as_text()
    self.assertIsNone(re.search(r"all-gather|all-to-all|collective-permute", hlo))


class TestPathwaysReshardNnxScanLayersFalse(unittest.TestCase):
  """scan_layers=False must no longer raise; the unscanned policy params reshard to the engine.

  The actual `reshard_pytree` runs through pathwaysutils (Pathways infra, not available off-cluster),
  so it's mocked to a pass-through — the test pins *our* change: the guard is gone and the policy
  params are pushed to the inference engine.
  """

  def test_unscanned_policy_pushes_params_to_engine(self):
    captured = {}

    class _Engine:

      def update_params(self, params):
        captured["params"] = params

    original_reshard = grpo_utils.reshard_pytree
    grpo_utils.reshard_pytree = lambda source, target, **kw: source  # pass-through (skip Pathways)
    try:
      policy = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
      shardings_model = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
      cfg = _make_grpo_config(scan_layers=False)
      grpo_utils.pathways_reshard_nnx(cfg, _Engine(), policy, shardings_model, shardings_model)
    finally:
      grpo_utils.reshard_pytree = original_reshard

    self.assertIn("params", captured)  # no NotImplementedError; engine received params
    pushed = jax.tree_util.tree_leaves(captured["params"])
    expected = jax.tree_util.tree_leaves(nnx.state(_MockTransformer(8, 4, nnx.Rngs(0)), nnx.Param))
    self.assertEqual(len(pushed), len(expected))


class TestGrpoHostOffloadNnx(unittest.TestCase):
  """optimizer_memory_host_offload must run and not change the math (only memory placement).

  The memory-kind move needs TPU host-offload, so `move_memory_to_device` is mocked to identity;
  the test verifies the surrounding plumbing (extract opt_state, device_put, nnx.update, then
  apply_gradients) runs and yields the same params as the no-offload step.
  """

  def _step(self, host_offload):
    """Run one GRPO `_train_step_nnx` with/without host-offload; return (loss, policy params)."""
    # pylint: disable=protected-access  # the test drives the internal _train_step_nnx
    policy = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(0))
    reference = _MockTransformer(vocab_size=8, embed_dim=4, rngs=nnx.Rngs(1))
    optimizer = nnx.Optimizer(policy, optax.sgd(0.1), wrt=nnx.Param)
    state = train_state_nnx.TrainStateNNX(policy, optimizer)
    state.reference_model = reference
    graphdef, flat_state = nnx.split(state)
    cfg = _make_grpo_config(
        gradient_accumulation_steps=1, gradient_clipping_threshold=0.0, optimizer_memory_host_offload=host_offload
    )
    sms = None
    original = maxtext_utils_nnx.move_memory_to_device
    if host_offload:
      mesh = jax.make_mesh((1,), ("x",))
      replicated = jax.tree.map(
          lambda _: jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()), nnx.state(state.optimizer)
      )
      sms = types.SimpleNamespace(optimizer=replicated)
      maxtext_utils_nnx.move_memory_to_device = lambda path, x: x  # identity (skip TPU memory kinds)
    try:
      new_flat, metrics = grpo_trainer._train_step_nnx(graphdef, cfg, sms, flat_state, _make_grpo_batch(B=2, G=2, S=6))
    finally:
      maxtext_utils_nnx.move_memory_to_device = original
    params = jax.tree_util.tree_leaves(nnx.to_pure_dict(nnx.state(nnx.merge(graphdef, new_flat).model, nnx.Param)))
    return float(metrics["scalar"]["learning/loss"]), params

  def test_host_offload_matches_no_offload(self):
    loss_off, params_off = self._step(host_offload=False)
    loss_on, params_on = self._step(host_offload=True)
    np.testing.assert_allclose(loss_on, loss_off, rtol=1e-6, atol=1e-6)
    for a, b in zip(params_on, params_off):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
  unittest.main()
