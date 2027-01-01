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

"""Ahead-of-time compilation tests for Tunix GRPO and `AbstractRLTrainingEngine`."""

# Every `_engine._private` below reads a member of the class under test from its own test.
# pylint: disable=protected-access

import contextlib
import dataclasses
import hashlib
import io
import os
import re
import subprocess
import sys
from typing import Any
import unittest
from unittest import mock

_REQUIRED_DEVICES = 4
_CHILD_ENV = "_MAXTEXT_RL_COMPILE_CHILD"
_IN_CHILD = os.environ.get(_CHILD_ENV) == "1"
if _IN_CHILD:
  os.environ["XLA_FLAGS"] = (
      f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
  ).strip()
  os.environ["JAX_PLATFORMS"] = "cpu"

from absl import app
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh
from maxtext.configs import maxtext_engine_types
from maxtext.configs import pyconfig
from maxtext.integration.tunix.tunix_adapter import TunixMaxTextAdapter
from maxtext.trainers.pre_train import train_compile as pre_train_compile
from maxtext.training_engine import base_engine_compile
from maxtext.training_engine import rl_engine
from maxtext.training_engine import rl_engine_compile
from maxtext.training_engine import memory_report
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.common import packing
from tunix.rl.infra.orchestrator import batch_assembly
from tunix.rl.infra.orchestrator import payload_builder
from tunix.sft import utils as sft_utils

pytestmark = [pytest.mark.post_training]

_SENTINEL = "RL_ENGINE_COMPILE_TESTS_PASSED"
_RAN = re.compile(rf"{_SENTINEL} ran=(\d+)")
_MULTI_DEVICE_BASE = parameterized.TestCase if _IN_CHILD else object


class GrpoCompileSubprocessTest(absltest.TestCase):
  """Launches the four-device Qwen3.5 Tunix AOT parity suite in a fresh CPU process."""

  def test_qwen35_tunix_aot_parity_on_a_four_device_cpu_mesh(self):
    """Runs `Qwen35CompileParityTest` in a child process with four CPU devices."""
    env = os.environ.copy()
    env["XLA_FLAGS"] = f"{env.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}".strip()
    env["JAX_PLATFORMS"] = "cpu"
    env[_CHILD_ENV] = "1"
    # The child imports `tests.utils.test_helpers`, which pytest puts on the path for us and a
    # bare interpreter does not.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    env["PYTHONPATH"] = os.pathsep.join([repo_root, env["PYTHONPATH"]]) if env.get("PYTHONPATH") else repo_root

    cmd = [sys.executable, __file__] if sys.executable else [sys.argv[0]]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    self.assertEqual(result.returncode, 0, report)
    ran = _RAN.search(result.stdout)
    # An exit status of 0 is also what a run that skipped everything produces.
    self.assertIsNotNone(ran, f"the child did not report a completed run\n{report}")
    self.assertGreater(int(ran.group(1)), 0, f"every test in the child skipped\n{report}")


def _tiny_overrides(data_parallelism: int = _REQUIRED_DEVICES) -> list[str]:
  """A tiny real decoder for GRPO AOT compilation tests."""
  return [
      "model_name=default",
      "enable_checkpointing=False",
      "convert_checkpoint_if_possible=False",
      "skip_jax_distributed_system=True",
      "enable_tensorboard=False",
      "record_internal_nn_metrics=False",
      "enable_dropout=False",
      "init_weights_seed=0",
      "dtype=float32",
      "weight_dtype=float32",
      "grad_dtype=float32",
      "remat_policy=none",
      "scan_layers=False",
      "attention=dot_product",
      "shard_mode=explicit",
      f"ici_data_parallelism={data_parallelism}",
      "ici_fsdp_parallelism=1",
      "ici_tensor_parallelism=1",
      "per_device_batch_size=1",
      "vocab_size=128",
      "base_emb_dim=64",
      "base_mlp_dim=128",
      "base_num_decoder_layers=2",
      "base_num_query_heads=4",
      "base_num_kv_heads=4",
      "head_dim=16",
      "max_target_length=32",
      "opt_type=adamw",
      "learning_rate=1e-2",
      "gradient_clipping_threshold=0.0",
      "warmup_steps_fraction=0.0",
      "learning_rate_final_fraction=1.0",
      "gradient_accumulation_steps=1",
      "profiler_steps=0",
  ]


def _config(*extra: str, data_parallelism: int = _REQUIRED_DEVICES, **overrides: Any) -> pyconfig.HyperParameters:
  """The tiny decoder, with each override replacing the default of the same key rather than repeating it."""
  extra_list = list(extra) + [f"{key}={value}" for key, value in overrides.items()]
  replaced = {override.split("=", 1)[0] for override in extra_list}
  defaults = [override for override in _tiny_overrides(data_parallelism) if override.split("=", 1)[0] not in replaced]
  return pyconfig.initialize(
      [
          "rl_engine_compile_test.py",
          get_test_config_path("base.yml"),
          "run_name=rl_engine_compile_test",
      ]
      + defaults
      + extra_list,
      config_class=maxtext_engine_types.CompileConfig,
  )


def _by_kernel(rows) -> dict[str, Any]:
  return {row.kernel: row for row in rows}


def _subtree_bytes(state, key: str, memory: int = 0) -> int:
  """Bytes per device of one top-level subtree, by the report's own per-leaf rule."""
  return sum(memory_report.per_device_bytes(leaf)[memory] for leaf in jax.tree.leaves(state[key]))


def _run_main(test: absltest.TestCase, *extra: str) -> str:
  """Runs `main` itself on this host's CPU and returns what it printed."""
  previous = jax.config.jax_default_prng_impl
  test.addCleanup(jax.config.update, "jax_default_prng_impl", previous)
  replaced = {override.split("=", 1)[0] for override in extra}
  defaults = [
      override
      for override in _tiny_overrides(1)
      if not override.startswith("ici_") and override.split("=", 1)[0] not in replaced
  ]
  argv = (
      [
          "",
          get_test_config_path("base.yml"),
          "run_name=engine_compile_main_test",
      ]
      + ["compile_topology=v6e-1", "compile_topology_num_slices=1"]
      + defaults
      + list(extra)
  )
  stdout = io.StringIO()
  with (
      mock.patch.dict(os.environ),
      mock.patch.object(
          pre_train_compile,
          "get_topology_mesh",
          maxtext_utils.get_mesh_from_config,
      ),
      contextlib.redirect_stdout(stdout),
  ):
    base_engine_compile.main(argv)
  return stdout.getvalue()


def _run_main_and_capture(test: absltest.TestCase, *extra: str) -> tuple[str, Any, Any, dict[str, Any]]:
  """`_run_main`, also returning the engine `main` compiled, the micro-batch it compiled for, and the executables."""
  calls = []
  compile_kernels = base_engine_compile.AbstractMaxTextEngine.compile_kernels

  def capture(engine, micro_batch, *args, **kwargs):
    compiled = compile_kernels(engine, micro_batch, *args, **kwargs)
    calls.append((engine, micro_batch, compiled))
    return compiled

  with mock.patch.object(base_engine_compile.AbstractMaxTextEngine, "compile_kernels", capture):
    output = _run_main(test, *extra)
  test.assertLen(calls, 1)
  return (output, *calls[0])


def _grpo_config_obj(temperature: float = 1.0, **kwargs: Any) -> algorithm_config.GRPOConfig:
  """Builds a `GRPOConfig` and sets its non-init `temperature` field."""
  cfg = algorithm_config.GRPOConfig(**kwargs)
  cfg.temperature = temperature
  return cfg


# The Tunix adapter needs a model with a Hugging Face config. Two sequences per micro-batch and two
# micro-batches per update, so the micro-batch is not the global batch; 8 of the 32 tokens are prompt,
# so the prompt and the completion differ in length. `shard_mode=auto` is the default, which the config
# Tunix builds for its trainer keeps. The temperature is not `GRPOConfig`'s default, so a compile that
# ignored `decode_sampling_temperature` would be seen.
_GRPO_OVERRIDES = (
    "loss=grpo",
    "model_name=qwen3-0.6b",
    "override_model_config=True",
    "shard_mode=auto",
    "per_device_batch_size=2",
    "gradient_accumulation_steps=2",
    "max_prefill_predict_length=8",
    "decode_sampling_temperature=0.7",
)


# A Qwen3.5 small enough to compile on CPU, whose four layers route each token to two of four experts: router
# replay needs a decoder whose MoE takes forced routing. `sparse_matmul=False` keeps the MoE off megablox, which
# XLA:CPU can only interpret, and the model's `mrope_section` needs `head_dim * partial_rotary_factor / 2 == 32`.
_QWEN35_OVERRIDES = (
    "model_name=qwen3.5-35b-a3b",
    "sparse_matmul=False",
    "base_num_decoder_layers=4",
    "base_emb_dim=64",
    "base_num_query_heads=2",
    "base_num_kv_heads=2",
    "head_dim=256",
    "base_mlp_dim=64",
    "base_moe_mlp_dim=64",
    "num_experts=4",
    "num_experts_per_tok=2",
    "gdn_key_head_dim=16",
    "gdn_value_head_dim=16",
    "gdn_num_key_heads=2",
    "gdn_num_value_heads=4",
    "gdn_chunk_size=16",
)


def _grpo_overrides(*extra: str) -> list[str]:
  """`_GRPO_OVERRIDES`, each of `extra` replacing the override of the same key."""
  replaced = {override.split("=", 1)[0] for override in extra}
  return [override for override in _GRPO_OVERRIDES if override.split("=", 1)[0] not in replaced] + list(extra)


def _grpo_config(*extra: str) -> pyconfig.HyperParameters:
  """The tiny decoder with `_grpo_overrides(*extra)`."""
  return _config(*_grpo_overrides(*extra), data_parallelism=1)


def _tree_bytes(tree) -> int:
  """Device bytes per device of every leaf in `tree`, by the report's own per-leaf rule."""
  return sum(memory_report.per_device_bytes(leaf)[0] for leaf in jax.tree.leaves(tree))


def _layout(payload) -> dict[str, Any]:
  """Each field of an `RLTrainerPayload` as `(shape, dtype)`, or as itself where it is None or `num_segments`."""
  layout = {}
  for field in dataclasses.fields(payload):
    value = getattr(payload, field.name)
    if field.name != "metadata":
      layout[field.name] = (tuple(value.shape), jnp.dtype(value.dtype)) if hasattr(value, "shape") else value
  return layout


def _assembled_micro_batch(
    cfg: pyconfig.HyperParameters, algo_cfg: algorithm_config.AlgorithmConfig
) -> datatypes.RLTrainerPayload:
  """One micro-batch as Tunix's orchestrator builds it for `algo_cfg`, from rollouts shorter than the padded lengths.

  The rollouts report their log-probabilities and a status. They go through
  `payload_builder.create_trainer_payloads` and `PaddedBatchAssembler`, and get
  the reference model's log-probabilities when `algo_cfg` needs them.
  """
  micro_batch_size = cfg.micro_batch_size_to_train_on
  prompt_length = cfg.max_prefill_predict_length
  completion_length = cfg.max_target_length - prompt_length
  rng = np.random.default_rng(0)
  items = []
  for index in range(micro_batch_size):
    completion = rng.integers(1, cfg.vocab_size, size=completion_length - 1 - index, dtype=np.int32)
    traj = {
        "prompt_tokens": rng.integers(1, cfg.vocab_size, size=prompt_length - 1, dtype=np.int32),
        "conversation_tokens": completion,
        "conversation_masks": np.ones(completion.size, np.float32),
        "old_logprobs": np.full(completion.size, -1.0, np.float32),
        "status": "SUCCEEDED",
    }
    items.append(datatypes.TrajectoryItem(prompt_id="prompt", group_index=index, traj=traj))
  payloads = payload_builder.create_trainer_payloads(
      items,
      rewards=[float(index % 2) for index in range(micro_batch_size)],
      algo_config=algo_cfg,
  )
  assembler = batch_assembly.PaddedBatchAssembler(
      batch_size=micro_batch_size,
      max_prompt_length=prompt_length,
      max_response_length=completion_length,
      pad_id=rl_engine_compile.GRPO_PAD_ID,
      num_generations=algo_cfg.num_generations,
      mini_batch_size=1,
  )
  batch = assembler.pack(payloads)[0]
  if algo_cfg.requires_reference_kl:
    batch = batch_assembly.with_ref_per_token_logps(batch, np.zeros(np.shape(batch.completion_ids), np.float32))
  return batch


def _orchestrator_micro_batch(
    cfg: pyconfig.HyperParameters,
    algo_cfg: algorithm_config.AlgorithmConfig,
    assembler,
    num_rollouts: int,
    routed: bool = False,
) -> datatypes.RLTrainerPayload:
  """The micro-batch Tunix's orchestrator hands the trainer from `num_rollouts` rollouts of the longest length allowed.

  As `StandardRLProgram` handles them: `payload_builder.create_trainer_payloads`
  a group at a time, tagged with their trajectory ids, fed to `assembler`, and
  given the reference model's log-probabilities when `algo_cfg` needs them. The
  rollouts are as long as `get_rl_micro_batch`'s, since lengths decide the
  layout, but their tokens, log-probabilities, rewards and, with `routed`,
  experts are random.
  """
  prompt_length = cfg.max_prefill_predict_length
  completion_length = cfg.max_target_length - prompt_length
  rng = np.random.default_rng(0)
  group_size = algo_cfg.num_generations
  payloads = []
  for prompt_index in range(-(-num_rollouts // group_size)):
    items = []
    for index in range(group_size):
      traj = {
          "prompt_tokens": rng.integers(1, cfg.vocab_size, size=prompt_length, dtype=np.int32),
          "conversation_tokens": rng.integers(1, cfg.vocab_size, size=completion_length, dtype=np.int32),
          "conversation_masks": np.ones(completion_length, np.float32),
          "old_logprobs": -rng.random(completion_length, dtype=np.float32),
          "status": "SUCCEEDED",
      }
      if routed:
        routing_shape = (
            prompt_length + completion_length,
            cfg.num_decoder_layers,
            cfg.num_experts_per_tok,
        )
        traj["routed_experts"] = rng.integers(0, cfg.num_experts, size=routing_shape, dtype=np.int16)
      items.append(datatypes.TrajectoryItem(prompt_id=f"prompt_{prompt_index}", group_index=index, traj=traj))
    raw_payloads = payload_builder.create_trainer_payloads(
        items,
        rewards=rng.random(group_size).tolist(),
        algo_config=algo_cfg,
    )
    for item, payload in zip(items, raw_payloads):
      payloads.append(
          dataclasses.replace(
              payload,
              metadata={**payload.metadata, "traj_id": item.traj_id},
          )
      )
  batches = [*assembler.feed(payloads[:num_rollouts]), *assembler.flush()]
  assert len(batches) == 1, f"the rollouts filled {len(batches)} micro-batches"
  batch = batches[0].payload
  if algo_cfg.requires_reference_kl:
    batch = batch_assembly.with_ref_per_token_logps(batch, np.zeros(np.shape(batch.completion_ids), np.float32))
  return batch


def _assert_same_layout(test: absltest.TestCase, actual, expected) -> None:
  """Asserts that two `RLTrainerPayload`s are laid out alike.

  The same `_layout`, and the same values wherever a value places a token: the
  masks, the segment ids and
  positions, which token ids are padding and which routing slots are unset.
  """
  test.assertEqual(_layout(actual), _layout(expected))
  for name in (
      "prompt_mask",
      "completion_mask",
      "segment_ids",
      "segment_positions",
  ):
    if getattr(expected, name) is not None:
      np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
  for name in ("prompt_ids", "completion_ids"):
    padding = [np.asarray(getattr(payload, name)) == rl_engine_compile.GRPO_PAD_ID for payload in (actual, expected)]
    np.testing.assert_array_equal(*padding, err_msg=f"padding in {name}")
  if expected.routed_experts is not None:
    unset = [
        packing.decode_routed_experts(np.asarray(payload.routed_experts), batched=True) == datatypes.UNSET_ROUTED_EXPERT
        for payload in (actual, expected)
    ]
    np.testing.assert_array_equal(*unset, err_msg="unset routing slots")


def _fwd_bwd_memory(compiled: dict[str, Any]) -> tuple[int, int]:
  """`fwd_bwd`'s argument and temporary bytes."""
  stats = compiled["fwd_bwd"].memory_analysis()
  return stats.argument_size_in_bytes, stats.temp_size_in_bytes


class GrpoCompileTest(parameterized.TestCase):
  """`loss`: the loss the engine's kernels are compiled with."""

  def test_main_compiles_grpo_loss(self):
    """`grpo` compiles every kernel through Tunix's GRPO loss, set up as Tunix's RL trainer sets up the engine."""
    output, engine, micro_batch, compiled = _run_main_and_capture(self, *_GRPO_OVERRIDES)
    cfg = engine._config

    self.assertIsInstance(engine.model, TunixMaxTextAdapter)
    self.assertEqual(engine.model._pad_id, rl_engine_compile.GRPO_PAD_ID)
    self.assertIs(engine._loss_fn, algo_core.grpo_loss_fn)
    self.assertTrue(engine._has_aux)
    inputs = engine._gen_model_input_fn(micro_batch)
    self.assertEqual(sorted(inputs), ["algo_config", "eos_id", "pad_id", "train_example"])
    self.assertIs(inputs["train_example"], micro_batch)
    self.assertEqual(
        (inputs["pad_id"], inputs["eos_id"]),
        (
            rl_engine_compile.GRPO_PAD_ID,
            rl_engine_compile.GRPO_EOS_ID,
        ),
    )
    # `GRPOConfig`'s defaults, but for the temperature.
    self.assertEqual(
        inputs["algo_config"],
        _grpo_config_obj(temperature=cfg.decode_sampling_temperature),
    )

    # Two sequences of 8 prompt and 24 completion tokens, laid out as Tunix lays out a micro-batch for this
    # algorithm.
    self.assertEqual(micro_batch.prompt_ids.shape, (2, 8))
    self.assertEqual(micro_batch.completion_ids.shape, (2, 24))
    self.assertEqual(_layout(micro_batch), _layout(_assembled_micro_batch(cfg, inputs["algo_config"])))

    # `fwd_bwd` takes the payload and returns GRPO's metrics, not those of MaxText's loss.
    batch = compiled["fwd_bwd"].args_info[0][2]
    self.assertEqual(list(batch), ["train_example"])
    self.assertEqual(_layout(batch["train_example"]), _layout(micro_batch))
    aux = compiled["fwd_bwd"].out_info[1]
    self.assertContainsSubset({"pg_clipfrac", "log_ratio/abs_mean", "kl"}, set(aux))
    self.assertNotIn("xent_sum", aux)

    # The payload is among `fwd_bwd`'s arguments, beside the model; Tunix's GRPO loss reads every
    # field of `micro_batch` (including `prompt_mask` via `explicit_token_mask`), so `jax.jit` keeps
    # the whole payload.
    state = engine.train_state_avals()
    rows = _by_kernel(memory_report.memory_report(compiled, state))
    self.assertEqual(
        rows["fwd_bwd"].argument,
        _subtree_bytes(state, "model") + _tree_bytes(micro_batch),
    )

    lines = output.splitlines()
    split = "Compiling Tunix's GRPO loss, for micro-batches of 2 sequences of 8" " prompt and 24 completion tokens."
    self.assertIn(split, lines)
    raw = [index for index, line in enumerate(lines) if line.startswith("Memory analysis: ")]
    verdict = [index for index, line in enumerate(lines) if line.startswith("TRAIN-KERNEL DEVICE PEAK: ")]
    self.assertLen(raw, len(base_engine_compile.KERNEL_NAMES))
    self.assertLen(verdict, 1)
    self.assertLess(lines.index(split), raw[0])
    self.assertLess(
        lines.index(split),
        lines.index("Jitting and compiling the engine's kernels..."),
    )
    self.assertGreater(verdict[0], raw[-1])

  def test_main_compiles_trainer_grpo_options(self):
    """The trainer's `GRPOConfig` options and log-probability chunk size reach the compiled program."""
    _, engine, micro_batch, compiled = _run_main_and_capture(
        self,
        *_GRPO_OVERRIDES,
        "grpo_config={beta: 0.0, use_rollout_logps: false}",
        "logps_chunk_size=4",
    )
    inputs = engine._gen_model_input_fn(micro_batch)
    self.assertEqual(
        inputs["algo_config"],
        _grpo_config_obj(
            temperature=engine._config.decode_sampling_temperature,
            beta=0.0,
            use_rollout_logps=False,
        ),
    )
    self.assertIsNone(micro_batch.ref_per_token_logps)
    self.assertIsNone(micro_batch.old_per_token_logps)
    self.assertEqual(inputs["compute_logps_chunk_size"], 4)

    # Tunix scans over the chunks, forward and backward, so the chunked program has more loops than the other.
    _, _, _, unchunked = _run_main_and_capture(self, *_GRPO_OVERRIDES)
    self.assertGreater(
        compiled["fwd_bwd"].as_text().count(" while("),
        unchunked["fwd_bwd"].as_text().count(" while("),
    )

  def test_main_compiles_maxtext_loss_by_default(self):
    """`maxtext`, the default, compiles MaxText's own loss on a pre-training batch, with no Tunix adapter."""
    # The default is `maxtext`, so passing `loss=maxtext` explicitly would compile the identical program.
    self.assertEqual(_config(data_parallelism=1).loss, "maxtext")
    output, engine, micro_batch, compiled = _run_main_and_capture(self)

    self.assertNotIsInstance(engine.model, TunixMaxTextAdapter)
    self.assertIsNone(engine._loss_fn)
    self.assertFalse(hasattr(engine, "_gen_model_input_fn"))
    self.assertEqual(
        micro_batch,
        base_engine_compile.get_shaped_micro_batch(engine._config),
    )
    self.assertIn("xent_sum", compiled["fwd_bwd"].out_info[1])
    self.assertNotIn("GRPO", output)

  def test_rejects_unknown_loss(self):
    """Verifies unknown `loss` values fail config validation."""
    with self.assertRaisesRegex(ValueError, r"loss\s+Input should be 'maxtext' or 'grpo'"):
      _config("loss=ppo", data_parallelism=1)

  @parameterized.named_parameters(
      # A non-zero `beta`, so the reference model's log-probabilities are present too.
      ("grpo_config_defaults", {}),
      ("no_kl_term", {"beta": 0.0}),
      ("old_logps_recomputed", {"use_rollout_logps": False}),
  )
  def test_rl_micro_batch_matches_tunix(self, grpo_config):
    """The payload has the fields Tunix gives such a micro-batch, with the same shapes and dtypes, and no others."""
    cfg = _grpo_config()
    algo_cfg = _grpo_config_obj(temperature=1.0, **grpo_config)

    micro_batch = rl_engine_compile.get_shaped_rl_micro_batch(cfg, algo_cfg, maxtext_utils.get_mesh_from_config(cfg))

    self.assertEqual(_layout(micro_batch), _layout(_assembled_micro_batch(cfg, algo_cfg)))

  def test_rl_micro_batch_needs_prompt_and_completion(self):
    """Verifies prompt length must be strictly between 0 and `max_target_length`."""
    algo_cfg = _grpo_config_obj(temperature=1.0)
    for prompt_length in (0, 32):
      with self.subTest(prompt_length=prompt_length):
        cfg = _grpo_config(f"max_prefill_predict_length={prompt_length}")
        with self.assertRaisesRegex(
            ValueError,
            r"needs 0 < max_prefill_predict_length < max_target_length",
        ):
          rl_engine_compile.get_shaped_rl_micro_batch(cfg, algo_cfg, maxtext_utils.get_mesh_from_config(cfg))

  def test_micro_batch_is_padded_and_unrouted_by_default(self):
    """Packing and router replay are off unless asked for, which leaves the micro-batch above."""
    cfg = _grpo_config()
    algo_cfg = _grpo_config_obj(temperature=1.0)

    micro_batch = rl_engine_compile.get_shaped_rl_micro_batch(cfg, algo_cfg, maxtext_utils.get_mesh_from_config(cfg))

    self.assertEqual(
        (
            cfg.max_seq_tokens_per_device,
            cfg.max_segments_per_packed_row,
            cfg.router_replay,
        ),
        (0, 0, False),
    )
    self.assertEqual(
        (
            micro_batch.segment_ids,
            micro_batch.num_segments,
            micro_batch.routed_experts,
        ),
        (None, None, None),
    )


# A 2 x 2 fsdp x expert mesh, over which a packed micro-batch has four rows. Abstract: only its axis sizes are read.
_FSDP_BY_EXPERT = AbstractMesh((2, 2), ("fsdp", "expert"))


class GrpoPackingCompileTest(parameterized.TestCase):
  """`max_seq_tokens_per_device`: the micro-batch Tunix's `SequencePackedBatchAssembler` builds."""

  @parameterized.named_parameters(
      # Two 32-token rollouts fill a 64-token row, under the cap of three. `GRPOConfig`'s defaults, so the
      # old policy's and the reference model's log-probabilities are packed too.
      ("tokens_bind", 64, 3, 2, {}),
      # Three reach the cap with 32 tokens of a 128-token row to spare, which stay padding.
      ("segments_bind", 128, 3, 3, {"beta": 0.0}),
      # One to a row, and uncapped, so Tunix allows as many sequences as a row has tokens.
      ("one_per_row_uncapped", 32, 0, 1, {"use_rollout_logps": False}),
      # Three fill a 96-token row exactly: the prompt counts towards a rollout's length, not just the completion.
      ("three_fill_a_row", 96, 0, 3, {}),
      # Groups of 16, more than the eight rollouts the four rows hold: the group count rounds up.
      ("groups_larger_than_the_micro_batch", 64, 3, 2, {"num_generations": 16}),
  )
  def test_packed_micro_batch_matches_tunix(self, tokens, segments, per_row, grpo_config):
    """The packed micro-batch is laid out as Tunix's assembler lays out the same rollouts.

    The assembler here is built with the numbers expected -- four rows of
    `tokens` -- rather than by
    `create_batch_assembler`, so a micro-batch sized or packed any other way
    fails. Four rows, for the 2 x 2
    mesh; the two sequences `per_device_batch_size` gives do not decide it.
    """
    cfg = _grpo_config(
        f"max_seq_tokens_per_device={tokens}",
        f"max_segments_per_packed_row={segments}",
    )
    algo_cfg = _grpo_config_obj(temperature=1.0, **grpo_config)
    assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=4,
        num_generations=algo_cfg.num_generations,
        mini_batch_size=1,
        max_packed_len=tokens,
        pad_id=rl_engine_compile.GRPO_PAD_ID,
        max_segments_per_packed_row=segments or None,
    )

    micro_batch = rl_engine_compile.get_rl_micro_batch(cfg, algo_cfg, _FSDP_BY_EXPERT)

    _assert_same_layout(
        self,
        micro_batch,
        _orchestrator_micro_batch(cfg, algo_cfg, assembler, num_rollouts=4 * per_row),
    )
    # The layout, spelled out: in every row, `per_row` sequences of 8 prompt and 24 scored completion tokens,
    # numbered from 1, each with its own positions, then padding, which is segment 0.
    padding = [0] * (tokens - 32 * per_row)
    row = {
        "segment_ids": (np.repeat(np.arange(1, per_row + 1), 32).tolist() + padding),
        "segment_positions": list(range(32)) * per_row + padding,
        "completion_mask": ([0.0] * 8 + [1.0] * 24) * per_row + padding,
    }
    for name, expected in row.items():
      self.assertEqual(getattr(micro_batch, name).tolist(), [expected] * 4, name)
    self.assertEqual(micro_batch.prompt_ids.shape, (4, 0))
    self.assertEqual(micro_batch.num_segments, (segments or tokens) + 1)
    # And the shapes the kernels are compiled for.
    self.assertEqual(
        _layout(rl_engine_compile.get_shaped_rl_micro_batch(cfg, algo_cfg, _FSDP_BY_EXPERT)),
        _layout(micro_batch),
    )

  @parameterized.named_parameters(
      ("fsdp_by_expert", (2, 2), ("fsdp", "expert"), 4),
      ("data_by_fsdp_transpose", (3, 2), ("data", "fsdp_transpose"), 6),
      # Tunix does not count axes that do not split the batch.
      (
          "context_and_tensor_not_counted",
          (3, 2, 2),
          ("fsdp", "context", "tensor"),
          3,
      ),
  )
  def test_packed_rows_follow_the_mesh(self, sizes, names, rows):
    """A packed micro-batch has a row per device of the axes the batch is split over, not a set number of sequences."""
    cfg = _grpo_config("max_seq_tokens_per_device=32")
    algo_cfg = _grpo_config_obj(temperature=1.0)

    micro_batch = rl_engine_compile.get_shaped_rl_micro_batch(cfg, algo_cfg, AbstractMesh(sizes, names))

    self.assertEqual(micro_batch.completion_ids.shape, (rows, 32))
    self.assertNotEqual(rows, cfg.micro_batch_size_to_train_on)

  def test_main_compiles_packed_micro_batch(self):
    """The compiled program reads the packed micro-batch and aggregates the loss per packed sequence.

    One row, as the mesh here is one device, holding two 32-token sequences; six
    segments, so `num_segments`
    is 7, a count no other dimension of this model has.
    """
    packing_overrides = (
        "max_seq_tokens_per_device=64",
        "max_segments_per_packed_row=6",
    )
    output, engine, micro_batch, compiled = _run_main_and_capture(self, *_grpo_overrides(*packing_overrides))

    self.assertEqual(
        (micro_batch.completion_ids.shape, micro_batch.num_segments),
        ((1, 64), 7),
    )
    batch = compiled["fwd_bwd"].args_info[0][2]["train_example"]
    self.assertEqual(_layout(batch), _layout(micro_batch))
    self.assertEqual(batch.num_segments, 7)
    # Every field is read; the prompt part is empty.
    state = engine.train_state_avals()
    rows = _by_kernel(memory_report.memory_report(compiled, state))
    self.assertEqual(
        rows["fwd_bwd"].argument,
        _subtree_bytes(state, "model") + _tree_bytes(micro_batch),
    )
    # Tunix's loss sums per segment, into `[rows, num_segments]`, only for a packed micro-batch.
    _, _, _, padded = _run_main_and_capture(self, *_GRPO_OVERRIDES)
    per_segment = re.compile(r"f32\[1,7\]")
    self.assertRegex(compiled["fwd_bwd"].as_text(), per_segment)
    self.assertNotRegex(padded["fwd_bwd"].as_text(), per_segment)
    self.assertIn(
        "Compiling Tunix's GRPO loss, for packed micro-batches of 1 x 64"
        " tokens, each row holding up to 6 sequences of up to 8 prompt and 24"
        " completion tokens.",
        output.splitlines(),
    )

  def test_micro_batch_follows_the_compiled_mesh(self):
    """The packed micro-batch `main` compiles for has a row per device of the mesh it compiles for, not of this host."""
    cfg = _grpo_config("max_seq_tokens_per_device=32")

    with mock.patch.object(rl_engine_compile, "AbstractRLTrainingEngine"):
      _, micro_batch = base_engine_compile._engine_and_micro_batch(cfg, _FSDP_BY_EXPERT)

    self.assertEqual(micro_batch.completion_ids.shape, (4, 32))

  def test_rejects_a_row_shorter_than_a_rollout(self):
    """Tunix's own check: 31 tokens cannot hold a 32-token rollout."""
    cfg = _grpo_config("max_seq_tokens_per_device=31")
    algo_cfg = _grpo_config_obj(temperature=1.0)

    with self.assertRaisesRegex(
        ValueError,
        r"=31 is smaller than the longest possible sequence",
    ):
      rl_engine_compile.get_rl_micro_batch(cfg, algo_cfg, _FSDP_BY_EXPERT)

  def test_rejects_options_that_would_be_ignored(self):
    """Verifies GRPO-only and packing-only options fail validation when inactive."""
    for option, value in (
        ("grpo_config", "{beta: 0.0}"),
        ("logps_chunk_size", 4),
        ("max_seq_tokens_per_device", 64),
        ("router_replay", True),
    ):
      with self.subTest(option=option):
        with self.assertRaisesRegex(ValueError, rf"so {option} would be ignored"):
          _config(f"{option}={value}", data_parallelism=1)
    with self.assertRaisesRegex(ValueError, r"so it needs max_seq_tokens_per_device"):
      _grpo_config("max_segments_per_packed_row=4")
    with self.assertRaisesRegex(
        ValueError,
        r"max_seq_tokens_per_device\s+Input should be greater than" r" or equal to 0",
    ):
      _grpo_config("max_seq_tokens_per_device=-1")

  def test_deprecated_max_seq_token_per_tpu_alias(self):
    """Deprecated `max_seq_token_per_tpu` maps to `max_seq_tokens_per_device` with warning and conflict check."""
    with mock.patch.object(maxtext_engine_types.pydantic_types.max_logging, "warning") as mock_warn:
      cfg = _grpo_config("max_seq_token_per_tpu=32")
    self.assertEqual(cfg.max_seq_tokens_per_device, 32)
    self.assertNotIn("max_seq_token_per_tpu", cfg.get_keys())
    alias_warnings = [c.args[0] for c in mock_warn.call_args_list if "max_seq_token_per_tpu" in c.args[0]]
    self.assertLen(alias_warnings, 1)
    self.assertIn("max_seq_tokens_per_device", alias_warnings[0])

    with mock.patch.object(maxtext_engine_types.pydantic_types.max_logging, "warning") as mock_warn:
      zero_alias_cfg = maxtext_engine_types.CompileConfig(
          loss="grpo",
          max_seq_tokens_per_device=64,
          max_seq_token_per_tpu=0,
      )
    self.assertEqual(zero_alias_cfg.max_seq_tokens_per_device, 64)
    zero_alias_warnings = [c.args[0] for c in mock_warn.call_args_list if "max_seq_token_per_tpu" in c.args[0]]
    self.assertLen(zero_alias_warnings, 1)

    with self.assertRaisesRegex(ValueError, r"Conflicting values.*\(64\).*\(32\)"):
      _grpo_config("max_seq_tokens_per_device=64", "max_seq_token_per_tpu=32")
    with self.assertRaisesRegex(ValueError, r"so max_seq_tokens_per_device would be ignored"):
      _config("max_seq_token_per_tpu=32", data_parallelism=1)
    with self.assertRaisesRegex(
        ValueError,
        r"max_seq_tokens_per_device\s+Input should be greater than or equal to 0",
    ):
      _grpo_config("max_seq_token_per_tpu=-1")


class GrpoRouterReplayCompileTest(parameterized.TestCase):
  """`router_replay`: the rollouts' MoE routing, wherever Tunix's batch assembler carries it."""

  def test_padded_micro_batch_carries_routed_experts(self):
    """The routing is laid out as `PaddedBatchAssembler` lays it out, in the compact dtype the trainer receives."""
    cfg = _grpo_config(*_QWEN35_OVERRIDES, "router_replay=True")
    algo_cfg = _grpo_config_obj(temperature=1.0)
    assembler = batch_assembly.PaddedBatchAssembler(
        batch_size=2,
        max_prompt_length=8,
        max_response_length=24,
        pad_id=rl_engine_compile.GRPO_PAD_ID,
        num_generations=algo_cfg.num_generations,
        mini_batch_size=1,
    )

    micro_batch = rl_engine_compile.get_rl_micro_batch(cfg, algo_cfg, maxtext_utils.get_mesh_from_config(cfg))

    _assert_same_layout(
        self,
        micro_batch,
        _orchestrator_micro_batch(cfg, algo_cfg, assembler, num_rollouts=2, routed=True),
    )
    # A row per sequence, a slot per prompt and completion token, and top 2 of 4 experts in each of 4 layers.
    self.assertEqual(
        (micro_batch.routed_experts.shape, micro_batch.routed_experts.dtype),
        ((2, 32, 4, 2), np.uint8),
    )

  def test_packed_micro_batch_routing_matches_tunix(self):
    """The packed micro-batch carries `routed_experts` exactly where `SequencePackedBatchAssembler` does."""
    cfg = _grpo_config(
        *_QWEN35_OVERRIDES,
        "router_replay=True",
        "max_seq_tokens_per_device=64",
    )
    algo_cfg = _grpo_config_obj(temperature=1.0)
    assembler = batch_assembly.SequencePackedBatchAssembler(
        batch_size=4,
        num_generations=algo_cfg.num_generations,
        mini_batch_size=1,
        max_packed_len=64,
        pad_id=rl_engine_compile.GRPO_PAD_ID,
    )
    expected = _orchestrator_micro_batch(cfg, algo_cfg, assembler, num_rollouts=8, routed=True)

    micro_batch = rl_engine_compile.get_rl_micro_batch(cfg, algo_cfg, _FSDP_BY_EXPERT)

    _assert_same_layout(self, micro_batch, expected)

  def test_main_compiles_router_replay(self):
    """The compiled program reads the routing: it takes exactly the routing's bytes more than without it."""
    _, _, _, unrouted = _run_main_and_capture(self, *_grpo_overrides(*_QWEN35_OVERRIDES))
    output, _, micro_batch, compiled = _run_main_and_capture(
        self,
        *_grpo_overrides(*_QWEN35_OVERRIDES, "router_replay=True"),
    )

    routed_experts = compiled["fwd_bwd"].args_info[0][2]["train_example"].routed_experts
    self.assertEqual((routed_experts.shape, routed_experts.dtype), ((2, 32, 4, 2), jnp.uint8))
    # `jax.jit` drops the arguments a program never reads.
    argument, _ = _fwd_bwd_memory(compiled)
    self.assertEqual(
        argument - _fwd_bwd_memory(unrouted)[0],
        _tree_bytes(micro_batch.routed_experts),
    )
    self.assertIn(
        "The trainer replays the rollouts' routing: each token's 2 experts in" " each of 4 layers.",
        output.splitlines(),
    )

  def test_main_compiles_packed_micro_batch_without_replay(self):
    """When the packed micro-batch has no routing, router replay leaves the program as it is, and the report says why."""
    packed = _grpo_overrides(*_QWEN35_OVERRIDES, "max_seq_tokens_per_device=64")
    probe_cfg = _grpo_config(*_QWEN35_OVERRIDES, "router_replay=True", "max_seq_tokens_per_device=64")
    probe_algo = _grpo_config_obj(temperature=1.0)
    if (
        rl_engine_compile.get_rl_micro_batch(
            probe_cfg, probe_algo, maxtext_utils.get_mesh_from_config(probe_cfg)
        ).routed_experts
        is not None
    ):
      self.skipTest("Tunix's packed assembler carries routed_experts; test_main_compiles_router_replay covers that.")
    _, _, _, unrouted = _run_main_and_capture(self, *packed)
    output, _, _, compiled = _run_main_and_capture(self, *packed, "router_replay=True")

    self.assertEqual(_fwd_bwd_memory(compiled), _fwd_bwd_memory(unrouted))
    self.assertIn(
        "router_replay is set, but Tunix's batch assembler drops"
        " routed_experts from this micro-batch, so the compiled trainer routes"
        " every token itself.",
        output.splitlines(),
    )

  def test_rejects_a_model_without_routed_experts(self):
    """Verifies `router_replay=True` fails on a dense model without routed experts."""
    cfg = _grpo_config("router_replay=True")
    algo_cfg = _grpo_config_obj(temperature=1.0)

    with self.assertRaisesRegex(ValueError, r"num_experts=1 leaves this model without routed experts"):
      rl_engine_compile.get_rl_micro_batch(cfg, algo_cfg, _FSDP_BY_EXPERT)


_QWEN35_PAD_ID = 3
_QWEN35_CP_AS_EP_OVERRIDES = {
    "custom_mesh_and_rule": "cp-as-ep",
    "ici_fsdp_parallelism": 2,
    "ici_expert_parallelism": 2,
}


def _qwen35_config(**overrides) -> pyconfig.HyperParameters:
  """A minimal Qwen3.5 MoE/GDN config covering both GDN and full-attention layers on 4 devices."""
  argv = [
      "rl_engine_compile_test.py",
      get_test_config_path("base.yml"),
      "model_name=qwen3.5-35b-a3b",
      "override_model_config=True",
      "run_name=engine_compile_parity_test",
      "enable_checkpointing=False",
      "convert_checkpoint_if_possible=False",
      "skip_jax_distributed_system=True",
      "enable_tensorboard=False",
      "log_config=False",
      "init_weights_seed=0",
      "dtype=float32",
      "weight_dtype=float32",
      "grad_dtype=float32",
      "scan_layers=True",
      "attention=dot_product",
      "sparse_matmul=False",
      "inhomogeneous_layer_cycle_interval=2",
      "base_num_decoder_layers=2",
      "base_emb_dim=64",
      "base_num_query_heads=2",
      "base_num_kv_heads=2",
      "head_dim=64",
      "partial_rotary_factor=1.0",
      "base_mlp_dim=64",
      "base_moe_mlp_dim=64",
      "num_experts=4",
      "num_experts_per_tok=2",
      "gdn_key_head_dim=16",
      "gdn_value_head_dim=16",
      "gdn_num_key_heads=2",
      "gdn_num_value_heads=2",
      "gdn_chunk_size=16",
      "vocab_size=32",
      "max_target_length=16",
      "per_device_batch_size=1",
      "profiler_steps=0",
  ]
  argv.extend(f"{key}={value}" for key, value in overrides.items())
  return pyconfig.initialize(argv, config_class=maxtext_engine_types.CompileConfig)


def _tunix_loss(model, input_tokens, positions, targets, weights):
  logits, _ = model(input_tokens, positions, None, None)
  log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  target_log_probs = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
  weights = weights.astype(jnp.float32)
  return sft_utils.WeightedMetric(unreduced_sum=-(target_log_probs * weights).sum(), denominator=weights.sum())


def _tunix_inputs(payload):
  return {
      "input_tokens": payload["inputs"],
      "positions": payload["inputs_position"],
      "targets": payload["targets"],
      "weights": payload["targets_segmentation"],
  }


_LOCATION = re.compile(r"loc\([^\n]*?\)")


def _stablehlo(lowered: jax.stages.Lowered) -> str:
  return _LOCATION.sub("", lowered.as_text())


def _digest(text: str) -> str:
  return hashlib.sha256(text.encode()).hexdigest()


def _lower_tunix(engine: rl_engine.RLTrainingEngine, cfg: pyconfig.HyperParameters) -> dict:
  engine.with_loss_fn(_tunix_loss).with_gen_model_input_fn(_tunix_inputs)
  return engine._lower_kernels(base_engine_compile.get_shaped_micro_batch(cfg))


class Qwen35CompileParityTest(_MULTI_DEVICE_BASE):
  """Qwen3.5 behind the Tunix adapter: the abstract engine against a live, randomly initialized one."""

  __test__ = False  # collected only via the subprocess entry point at the top of this file.

  _default_artifacts: tuple[Any, Any, dict[str, dict[str, Any]]] | None = None

  @classmethod
  def _get_default_artifacts(cls):
    """Returns cached `(abstract_engine, live_engine, lowered_kernels)` for the `cp-as-ep` rule set."""
    if cls._default_artifacts is None:
      cfg = _qwen35_config(**_QWEN35_CP_AS_EP_OVERRIDES)
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      wrap = {"wrap_with_tunix_adapter": True, "tokenizer_pad_id": _QWEN35_PAD_ID}
      abstract = rl_engine_compile.AbstractRLTrainingEngine(cfg, mesh, **wrap)
      live = rl_engine.RLTrainingEngine(cfg, mesh=mesh, **wrap)
      cls._default_artifacts = (
          abstract,
          live,
          {"abstract": _lower_tunix(abstract, cfg), "live": _lower_tunix(live, cfg)},
      )
    return cls._default_artifacts

  def _assert_io_equivalent(self, actual, expected, label: str) -> None:
    """Asserts two lowered `args_info`/`out_info` trees match in structure, dtype, shape, and device sharding."""
    actual_leaves, actual_treedef = jax.tree.flatten(actual)
    expected_leaves, expected_treedef = jax.tree.flatten(expected)
    self.assertEqual(actual_treedef, expected_treedef, label)
    for a, e in zip(actual_leaves, expected_leaves, strict=True):
      if hasattr(a, "shape") and hasattr(e, "shape"):
        self.assertEqual((a.shape, a.dtype), (e.shape, e.dtype), label)
        a_sharding = getattr(a, "sharding", None)
        e_sharding = getattr(e, "sharding", None)
        self.assertEqual(
            isinstance(a_sharding, jax.sharding.Sharding),
            isinstance(e_sharding, jax.sharding.Sharding),
            f"{label}: sharding presence mismatch ({a_sharding} vs {e_sharding})",
        )
        if isinstance(a_sharding, jax.sharding.Sharding) and isinstance(e_sharding, jax.sharding.Sharding):
          self.assertEqual(a_sharding.memory_kind, e_sharding.memory_kind, label)
          self.assertTrue(a_sharding.is_equivalent_to(e_sharding, len(a.shape)), f"{label}: {a_sharding} != {e_sharding}")
      else:
        self.assertEqual(a, e, label)

  def test_abstract_engine_matches_live_engine(self):
    """Verifies `AbstractRLTrainingEngine` lowers identical StableHLO and shardings as a live engine."""
    abstract, live, lowered = self._get_default_artifacts()

    for engine, label in ((abstract, "abstract"), (live, "live")):
      self.assertIsInstance(engine.model, TunixMaxTextAdapter, label)
      self.assertEqual(engine.model._pad_id, _QWEN35_PAD_ID, label)
      self.assertIsNone(engine.model.config, label)
    self.assertEqual(abstract.model.use_no_op_mappings, live.model.use_no_op_mappings)

    for name in base_engine_compile.KERNEL_NAMES:
      with self.subTest(kernel=name):
        self.assertEqual(
            _digest(_stablehlo(lowered["abstract"][name])),
            _digest(_stablehlo(lowered["live"][name])),
            f"{name}: the abstract engine lowers a different program",
        )
        self._assert_io_equivalent(
            lowered["abstract"][name].args_info,
            lowered["live"][name].args_info,
            f"{name}: abstract vs live args_info differ",
        )
        self._assert_io_equivalent(
            lowered["abstract"][name].out_info,
            lowered["live"][name].out_info,
            f"{name}: abstract vs live out_info differ",
        )

  def test_pad_id_changes_hlo(self):
    """Verifies changing `tokenizer_pad_id` changes the lowered HLO."""
    cfg = _qwen35_config(**_QWEN35_CP_AS_EP_OVERRIDES)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    _, _, default_lowered = self._get_default_artifacts()

    abstract = rl_engine_compile.AbstractRLTrainingEngine(
        cfg, mesh, wrap_with_tunix_adapter=True, tokenizer_pad_id=_QWEN35_PAD_ID + 4
    )
    lowered_abstract = _lower_tunix(abstract, cfg)

    self.assertNotEqual(
        _digest(_stablehlo(lowered_abstract["fwd_bwd"])),
        _digest(_stablehlo(default_lowered["live"]["fwd_bwd"])),
        "a different pad id left fwd_bwd unchanged, so the parity test cannot see the wrap",
    )


_SUITE = (Qwen35CompileParityTest,)


def _main(_argv):
  """Runs the multi-device Qwen3.5 Tunix XAOT parity suite inside the child subprocess."""
  if jax.device_count() < _REQUIRED_DEVICES:
    raise SystemExit(
        f"needs {_REQUIRED_DEVICES} devices, got {jax.device_count()}; run this through pytest, which sets "
        f"XLA_FLAGS=--xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
    )
  _loader = unittest.defaultTestLoader
  _result = unittest.TextTestRunner(verbosity=2).run(
      unittest.TestSuite(_loader.loadTestsFromTestCase(cls) for cls in _SUITE)
  )
  if not _result.wasSuccessful():
    sys.exit(1)
  print(f"{_SENTINEL} ran={_result.testsRun - len(_result.skipped)}")


if __name__ == "__main__":
  if _IN_CHILD:
    app.run(_main, argv=[sys.argv[0]])
  else:
    absltest.main()
