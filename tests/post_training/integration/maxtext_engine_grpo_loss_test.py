# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Drives MaxTextTrainingEngine with Tunix's real GRPO loss, end to end.

Every other engine test uses a hand-written loss. This one uses
`tunix.rl.algo.algo_core.grpo_loss_fn` itself, on a real `TrainExample`, against real Qwen3-0.6B
weights -- the combination the RL post-training path actually runs.

It asserts both that a parameter moved *and* that `get_metrics()` carries the loss.
Asserting only the first would pass while metrics silently went missing, which is exactly
how a parity check once compared against a fabricated 0.0.

Requires a TPU and read access to the public checkpoint bucket.
"""

import dataclasses
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.training_engine import maxtext_engine
from maxtext.training_engine import metrics as metrics_module
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

from tunix.rl import common as tunix_common
from tunix.rl.algo import algo_core

pytestmark = [
    pytest.mark.external_training,  # reads the checkpoint from GCS
    pytest.mark.post_training,
    pytest.mark.integration_test,
    pytest.mark.tpu_only,
]

# Qwen3 special tokens: <|endoftext|> as pad, <|im_end|> as eos. pad_id is load-bearing --
# without it the adapter leaves decoder_segment_ids as None, MaxText falls back to
# causal-only masking, and pad positions get attended to, silently corrupting log-probs.
_PAD_ID = 151643
_EOS_ID = 151645

_CHECKPOINT = "gs://maxtext-model-checkpoints/qwen3-0.6b/2025-10-27/scanned/0/items"


def _config(**overrides) -> pyconfig.HyperParameters:
  """Qwen3-0.6B from a scanned params-only checkpoint.

  `model_name=default` cannot be substituted to make this cheap: TunixMaxTextAdapter looks
  the model up in HF_MODEL_CONFIGS, which has no 'default' entry.
  """
  argv = [
      "maxtext_engine_grpo_loss_test.py",
      get_test_config_path("base.yml"),
      "model_name=qwen3-0.6b",
      "run_name=maxtext_engine_grpo_loss_test",
      # load_parameters_path requires enable_checkpointing=True; the config validator
      # rejects the combination outright otherwise.
      "enable_checkpointing=True",
      f"load_parameters_path={_CHECKPOINT}",
      "scan_layers=True",
      # Never reach out to HuggingFace from a test.
      "convert_checkpoint_if_possible=False",
      "init_weights_seed=42",
      "dtype=float32",
      "weight_dtype=float32",
      "grad_dtype=float32",
      "enable_tensorboard=False",
      "record_internal_nn_metrics=False",
      "skip_jax_distributed_system=True",
      "gradient_accumulation_steps=1",
      # The LR schedule warms up linearly from zero, so lr(step=0) == 0 and a single
      # optimizer step would be a silent no-op that reports healthy gradients.
      "warmup_steps_fraction=0.0",
      "learning_rate=1e-4",
      "micro_batch_size_to_train_on=2",
      "max_target_length=64",
      # The KL assertion compares log-probs from two code paths -- tunix's
      # compute_per_token_logps and the engine's sharded forward -- which at bf16 disagree by
      # ~2e-2 near -12.6, and low_var_kl squares that into a KL of ~1e-4. fp32 fixes it.
      "matmul_precision=highest",
  ]
  argv.extend(f"{k}={v}" for k, v in overrides.items())
  return pyconfig.initialize(argv)


@dataclasses.dataclass(frozen=True)
class _GrpoConfig:
  """The fields `algo_core.grpo_loss_fn` reads off its algo_config."""

  beta: float = 0.04
  epsilon: float = 0.2
  epsilon_high: float = 0.2
  loss_algo: str = "grpo"
  loss_agg_mode: str = "token-mean"
  temperature: float = 1.0
  kl_loss_mode: str = "low_var_kl"
  kl_clamp_value: float | None = None
  epsilon_c: float | None = None
  # Tunix's AlgorithmConfig default. Inert here: these examples carry no old_per_token_logps.
  use_rollout_logps: bool = True
  # Tunix's AlgorithmConfig defaults for the sampler-agreement and score-centering knobs: all off.
  sampler_is: str | None = None
  sampler_is_threshold: float | None = 2.0
  sampler_rs: str | None = None
  sampler_rs_min: float | None = None
  sampler_rs_max: float | None = None
  seq_logprob_error_threshold: float | None = None
  score_centering: bool = False
  score_centering_eps: float = 1e-6


def _train_example(
    model,
    algo_config: _GrpoConfig,
    batch: int = 2,
    prompt_len: int = 8,
    completion_len: int = 8,
) -> tunix_common.TrainExample:
  """Builds a TrainExample whose reference log-probs come from the model itself.

  The reference must be the model's own log-probs, which is the state at step 0 of a real
  GRPO run (policy == reference, so KL == 0). Inventing them makes the KL term meaningless
  rather than merely imprecise: real log-probs here are near -12.6, so a fabricated
  N(0, 0.1) reference gives `r = exp(ref - logp)` around e^12.6 and a loss in the 1e8
  range -- which still satisfies every "did it run" assertion.

  They are computed before the TrainExample is constructed so that no half-built example
  exists. `ref_per_token_logps=None` is not merely incomplete: grpo_loss_fn guards its KL
  block on that field being set but references kl_loss unconditionally in the beta branch,
  so a None reference raises UnboundLocalError whenever beta != 0.
  """
  rng = np.random.default_rng(0)
  # Ids well clear of the special tokens, so masking is unambiguous.
  prompt_ids = jnp.asarray(rng.integers(1000, 2000, size=(batch, prompt_len)), dtype=jnp.int32)
  completion_ids = jnp.asarray(rng.integers(1000, 2000, size=(batch, completion_len)), dtype=jnp.int32)

  graphdef, state = nnx.split(model)
  ref_logps = tunix_common.compute_per_token_logps(
      graphdef,
      state,
      prompt_tokens=prompt_ids,
      completion_tokens=completion_ids,
      pad_id=_PAD_ID,
      eos_id=_EOS_ID,
      stop_gradient=True,
      temperature=algo_config.temperature,
  )
  if isinstance(ref_logps, tuple):
    ref_logps = ref_logps[0]

  return tunix_common.TrainExample(
      prompt_ids=prompt_ids,
      prompt_mask=jnp.ones((batch, prompt_len), dtype=jnp.int32),
      completion_ids=completion_ids,
      completion_mask=jnp.ones((batch, completion_len), dtype=jnp.int32),
      advantages=jnp.asarray(rng.normal(size=(batch,)), dtype=jnp.float32),
      ref_per_token_logps=ref_logps,
      # None here is fine and idiomatic: grpo_loss_fn falls back to
      # stop_gradient(per_token_logps), making the importance ratio exactly 1.
      old_per_token_logps=None,
  )


def _param_leaves(model) -> list[np.ndarray]:
  return [np.asarray(leaf) for leaf in jax.tree.leaves(nnx.to_pure_dict(nnx.state(model, nnx.Param)))]


def _grpo_model_input(algo_config: _GrpoConfig):
  """Returns grpo_loss_fn's keyword arguments for a payload.

  Tunix's loss is used directly, with no adapter closure. Setting this as the engine's
  `gen_model_input_fn` tells it to invoke the loss Tunix's way, `loss_fn(model, **inputs)`,
  and the dict below is already exactly grpo_loss_fn's keyword arguments -- which is what
  the orchestrator's own `_grpo_model_input` produces in the real pipeline.
  """
  return lambda payload: {
      "train_example": payload,
      "algo_config": algo_config,
      "pad_id": _PAD_ID,
      "eos_id": _EOS_ID,
  }


def _mean(metric) -> float:
  """Reduces a WeightedMetric to one number the way `process_metrics` does.

  `WeightedMetric.compute()` is elementwise -- `unreduced_sum * compute_scale()` -- so a
  buffer holding several micro-batches returns one value per micro-batch, not their mean.
  """
  return float(np.mean(np.asarray(metric.compute())))


@dataclasses.dataclass(frozen=True)
class _HostArraySnapshot:
  """Host-side copy of a JAX array and its target sharding."""

  value: np.ndarray
  sharding: jax.sharding.Sharding


def _snapshot_to_host(state):
  """Copies non-PRNG JAX arrays to host RAM so donated updates cannot alias the cached state."""

  def _capture_leaf(x):
    if not isinstance(x, jax.Array):
      return x
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
      return jax.random.clone(x)
    return _HostArraySnapshot(np.array(jax.device_get(x), copy=True), x.sharding)

  return jax.tree.map(_capture_leaf, state)


def _restore_from_host(snapshot):
  """Restores fresh sharded JAX arrays and cloned PRNG keys from a host snapshot."""

  def _restore_leaf(x):
    if isinstance(x, _HostArraySnapshot):
      return jax.device_put(x.value, x.sharding)
    if isinstance(x, jax.Array) and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
      return jax.random.clone(x)
    return x

  return jax.tree.map(_restore_leaf, snapshot)


class MaxTextEngineGrpoLossTest(absltest.TestCase):
  """The engine driven by Tunix's own GRPO loss, not a stand-in."""

  _fixture_cache = {}

  @classmethod
  def tearDownClass(cls):
    cls._fixture_cache.clear()
    super().tearDownClass()

  @classmethod
  def _get_engine_and_payload(cls):
    """Returns a fresh engine from the once-restored Qwen3-0.6B checkpoint and its GRPO payload.

    Caches a host-RAM snapshot of the restored model state and reference log-probs per class so
    the 2.4 GB GCS checkpoint is downloaded once and both tests share the same mesh-aligned batch
    shape without duplicating HBM. Each subsequent test restores fresh sharded device buffers via
    `jax.device_put`, freshly cloned PRNG keys, fresh `nnx.Variable` wrappers (`copy=True`), and
    a fresh engine/optimizer so `engine.update()`'s `donate_argnums=(0,)` buffer donation cannot
    invalidate cached weights regardless of test execution order.

    `MaxTextEngineGrpoLossTest` runs in `tpu-post-training-integration`, which falls back to
    per-test `pytest-split` instead of `tests/utils/class_split.py` whenever `total_workers > 1`
    in `.github/workflows/run_tests_against_package.yml` (`*-unit` guard around line 441;
    `MAX_TPU_WORKERS=3`). This cache avoids duplicate work while `tpu-post-training-integration`
    stays at 1 worker, but if it ever grows to 2+ workers (or falls back to `MAX_TPU_WORKERS=3`),
    the two tests can land on separate shards and each will download the checkpoint and compile
    `fwd_bwd`. If that happens, switch TPU integration flavors to `class_split.py` so cached
    classes stay together on one shard.
    """
    key = jax.device_count()
    if key not in cls._fixture_cache:
      cfg = _config()
      mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      # The batch must divide data x fsdp, which only the mesh knows. A batch those devices
      # cannot split is padded by XLA into all-zero sequences that mask themselves out of
      # attention, returning NaN on the pad token's embedding row under a finite loss. Splash
      # asserts on this ratio ("Batch dimension should be shardable"); dot_product does not.
      batch = int(mesh.shape["data"] * mesh.shape["fsdp"])
      if cfg.micro_batch_size_to_train_on != batch:
        cfg = _config(micro_batch_size_to_train_on=batch)
      algo_config = _GrpoConfig()

      engine = maxtext_engine.MaxTextTrainingEngine(
          cfg,
          mesh=mesh,
          # grpo_loss_fn calls the model with Tunix's signature, so the adapter wrap is
          # needed for the loss itself, not only for weight sync.
          wrap_with_tunix_adapter=True,
          tokenizer_pad_id=_PAD_ID,
      )
      graphdef, initial_state = nnx.split(engine.model)
      snapshot_state = _snapshot_to_host(initial_state)
      payload = _train_example(engine.model, algo_config, batch=batch)
      cls._fixture_cache[key] = (cfg, mesh, algo_config, graphdef, snapshot_state, payload)
      return engine, algo_config, payload

    cfg, mesh, algo_config, graphdef, snapshot_state, payload = cls._fixture_cache[key]
    cloned_model = nnx.merge(graphdef, _restore_from_host(snapshot_state), copy=True)
    with mock.patch.object(model_creation_utils, "from_pretrained", return_value=cloned_model):
      engine = maxtext_engine.MaxTextTrainingEngine(
          cfg,
          mesh=mesh,
          wrap_with_tunix_adapter=True,
          tokenizer_pad_id=_PAD_ID,
      )
    return engine, algo_config, payload

  def test_grpo_loss_drives_a_training_step(self):
    engine, algo_config, payload = self._get_engine_and_payload()
    self.assertEqual(type(engine.model).__name__, "TunixMaxTextAdapter")

    returned = engine.with_loss_fn(algo_core.grpo_loss_fn, has_aux=True).with_gen_model_input_fn(
        _grpo_model_input(algo_config)
    )
    self.assertIs(returned, engine)

    before = _param_leaves(engine.model)

    engine.fwd_bwd(payload)
    new_step = engine.update()

    after = _param_leaves(engine.model)
    max_delta = max(float(np.max(np.abs(a - b))) for a, b in zip(after, before))

    # Half one of the gate: real gradients reached the weights.
    self.assertGreater(max_delta, 0.0, "no parameter moved, so no training happened")
    self.assertIsInstance(new_step, int)
    self.assertEqual(new_step, 1)
    self.assertEqual(engine.train_step, 1)

    # Half two, asserted separately: the step is only meaningful if its metrics survived.
    buf = engine.get_metrics(clear_cache=True)
    self.assertNotEqual(buf.id, maxtext_engine.EMPTY_METRICS_BUFFER_ID)
    self.assertIn("loss", buf.weighted_metrics)

    loss = float(jnp.asarray(buf.weighted_metrics["loss"].compute()).reshape(-1)[0])
    self.assertTrue(np.isfinite(loss), f"loss is not finite: {loss}")
    # A GRPO loss is order 1. A far larger value still satisfies every assertion above but
    # means the reference log-probs were wrong -- see _train_example.
    self.assertLess(abs(loss), 100.0, f"loss {loss} is implausible for GRPO")

    # Policy and reference are the same weights here, so the KL term must vanish.
    kl = float(jnp.asarray(buf.weighted_metrics["kl"].compute()).reshape(-1)[0])
    self.assertAlmostEqual(kl, 0.0, places=4)

    # The real GRPO aux is mixed: WeightedMetrics and plain arrays must land in
    # different buckets.
    self.assertIn("kl_loss", buf.weighted_metrics)
    self.assertIn("learning_rate", buf.scalar_metrics)
    self.assertNotIn("learning_rate", buf.weighted_metrics)

  def test_eval_step_matches_fwd_bwd_and_leaves_training_untouched(self):
    """`eval_step` against the real GRPO loss."""
    engine, algo_config, payload = self._get_engine_and_payload()
    engine.with_loss_fn(algo_core.grpo_loss_fn, has_aux=True).with_gen_model_input_fn(_grpo_model_input(algo_config))

    # Open a training step. This is also the reference forward pass eval is compared against.
    engine.fwd_bwd(payload)
    train_loss_metric = engine.get_metrics(clear_cache=False).weighted_metrics["loss"]
    train_loss = _mean(train_loss_metric)
    per_call_entries = train_loss_metric.unreduced_sum.size

    before = _param_leaves(engine.model)
    micro_steps_before = engine.micro_step_count
    self.assertEqual(engine.train_step, 0)

    with mock.patch.object(engine._metrics_logger, "write_metrics") as write_metrics:  # pylint: disable=protected-access
      with engine.eval_context():
        engine.eval_step(payload)
        engine.eval_step(payload)

    for a, b in zip(_param_leaves(engine.model), before):
      self.assertTrue(np.array_equal(a, b), "eval_step mutated a model parameter")
    self.assertEqual(engine.train_step, 0)
    self.assertEqual(engine.micro_step_count, micro_steps_before)

    # Eval must not reach the train recorder
    train_buf = engine.get_metrics(clear_cache=False)
    self.assertEqual(train_buf.weighted_metrics["loss"].unreduced_sum.size, per_call_entries)
    self.assertEqual(train_buf.mode, metrics_module.Mode.TRAIN)

    # Leaving the context writes the metrics once
    self.assertEqual(write_metrics.call_count, 1)
    eval_buf = write_metrics.call_args.args[0]
    self.assertEqual(write_metrics.call_args.kwargs["mode"], metrics_module.Mode.EVAL)
    self.assertEqual(eval_buf.mode, metrics_module.Mode.EVAL)
    self.assertEqual(eval_buf.id, 0)

    # Both micro-batches accumulated into that single buffer.
    eval_loss_metric = eval_buf.weighted_metrics["loss"]
    self.assertEqual(eval_loss_metric.unreduced_sum.size, 2 * per_call_entries)

    eval_loss = _mean(eval_loss_metric)
    self.assertAlmostEqual(eval_loss, train_loss, places=4)

    # Eval never records a learning rate
    self.assertNotIn("learning_rate", eval_buf.scalar_metrics)


if __name__ == "__main__":
  absltest.main()
