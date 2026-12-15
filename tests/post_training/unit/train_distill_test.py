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


"""Unit tests for the Distillation Trainer."""

import json
import os
import pytest

pytest.importorskip("tunix")
pytestmark = [pytest.mark.tpu_only, pytest.mark.post_training]

import shutil
import tempfile
from types import SimpleNamespace  # pylint: disable=no-name-in-module
import unittest
from typing import Literal
from unittest import mock
import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
import optax
import orbax.checkpoint as ocp
from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from jax.sharding import Mesh

# Import the module under test
from maxtext.common.common_types import UntrainableParam
from maxtext.trainers.post_train.distillation import train_distill
from maxtext.trainers.post_train.distillation import distillation_utils
from maxtext.trainers.post_train.distillation import lti_utils
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT, MAXTEXT_CONFIGS_DIR
from tests.utils.test_helpers import get_test_config_path

DEFAULT_DATA_SHARDING = [
    "data",
    "stage",
    "fsdp",
    "fsdp_transpose",
    "sequence",
    "context",
    "context_autoregressive",
    "tensor",
    "tensor_sequence",
    "expert",
    "autoregressive",
]


# pylint: disable=protected-access
class TrainDistillTest(unittest.TestCase):

  def setUp(self):
    self.test_dir = tempfile.mkdtemp()

  def tearDown(self):
    shutil.rmtree(self.test_dir)

  def test_maxtext_to_tunix_iterator(self):
    """Verifies the adapter correctly converts dictionary batches to dataclasses."""

    # 1. Create a dummy iterator that simulates MaxText data loader
    dummy_batch = {
        "inputs": np.array([[10, 11]]),
        "inputs_position": np.array([[0, 1]]),
        "inputs_segmentation": np.array([[1, 1]]),
        "targets": np.array([[11, 12]]),
    }

    dummy_iter = iter([dummy_batch])

    # 2. Initialize Adapter
    adapter = distillation_utils.MaxTextToTunixIterator(dummy_iter)

    # 3. Fetch Batch
    tunix_input = next(adapter)

    # 4. Verify Fields
    self.assertIsInstance(tunix_input, distillation_utils.MaxTextTrainingInput)
    np.testing.assert_array_equal(tunix_input.input_tokens, dummy_batch["inputs"])
    np.testing.assert_array_equal(tunix_input.positions, dummy_batch["inputs_position"])
    np.testing.assert_array_equal(tunix_input.decoder_segment_ids, dummy_batch["inputs_segmentation"])
    np.testing.assert_array_equal(tunix_input.targets, dummy_batch["targets"])

    # Verify constructed mask (segmentation != 0)
    expected_mask = dummy_batch["inputs_segmentation"] != 0
    np.testing.assert_array_equal(tunix_input.input_mask, expected_mask)

  def test_maxtext_to_tunix_iterator_sft(self):
    """Verifies SFT-related fields are handled correctly."""
    # 1. Create a dummy batch with SFT fields
    dummy_batch_sft = {
        "inputs": np.array([[10, 11]]),
        "inputs_position": np.array([[0, 1]]),
        "targets": np.array([[11, 12]]),
        "targets_position": np.array([[100, 101]]),  # Custom position
        "targets_segmentation": np.array([[0, 1]]),  # Custom segmentation (mask)
    }
    dummy_iter_sft = iter([dummy_batch_sft])

    # 2. Initialize Adapter and get output
    adapter_sft = distillation_utils.MaxTextToTunixIterator(dummy_iter_sft)
    tunix_input_sft = next(adapter_sft)

    # 3. Verify SFT fields are passed through
    self.assertIsInstance(tunix_input_sft, distillation_utils.MaxTextTrainingInput)
    np.testing.assert_array_equal(tunix_input_sft.targets_position, dummy_batch_sft["targets_position"])
    np.testing.assert_array_equal(tunix_input_sft.targets_segmentation, dummy_batch_sft["targets_segmentation"])

  def test_maxtext_to_tunix_iterator_packed_fallback(self):
    """Verifies fallback behavior when segmentation is missing."""
    dummy_batch = {
        "inputs": np.array([[10, 11]]),
        "inputs_position": np.array([[0, 1]]),
        "targets": np.array([[11, 12]]),
    }
    dummy_iter = iter([dummy_batch])
    adapter = distillation_utils.MaxTextToTunixIterator(dummy_iter)
    tunix_input = next(adapter)

    self.assertIsNone(tunix_input.decoder_segment_ids)
    self.assertTrue(np.all(tunix_input.input_mask))

  def test_maxtext_to_tunix_iterator_max_steps(self):
    """Verifies max_steps bounds the adapter and can be lowered while iterating."""
    batch = {"inputs": np.array([[1]]), "inputs_position": np.array([[0]]), "targets": np.array([[2]])}
    self.assertEqual(len(list(distillation_utils.MaxTextToTunixIterator(iter([batch] * 5), max_steps=3))), 3)
    self.assertEqual(len(list(distillation_utils.MaxTextToTunixIterator(iter([batch] * 5)))), 5)

    adapter = distillation_utils.MaxTextToTunixIterator(iter([batch] * 5), max_steps=4)
    next(adapter)
    next(adapter)
    adapter.stop_after_yielded()
    with self.assertRaises(StopIteration):
      next(adapter)
    self.assertEqual(adapter.num_yielded, 2)

  def test_offline_grpo_batches(self):
    """Caches len(advantages) // batch batches with step-0 log-probs and per-sequence advantages, then cycles."""
    adv_path = os.path.join(self.test_dir, "adv.npy")
    np.save(adv_path, np.array([1.0, -1.0, 0.5, -0.5, 9.0], np.float32))  # 2 full batches of 2; the tail is dropped.
    config = mock.Mock(distill_offline_grpo_advantages_path=adv_path, global_batch_size_to_load=2, data_shuffle_seed=0)
    batches = [
        {
            "inputs": jnp.full((2, 3), i, jnp.int32),
            "inputs_position": jnp.tile(jnp.arange(3), (2, 1)),
            "targets": jnp.full((2, 3), i + 1, jnp.int32),
        }
        for i in range(4)
    ]
    strategy = mock.Mock()
    strategy.student_forward_fn = lambda model, input_tokens, **kwargs: distillation_utils.DistillationForwardOutput(
        logits=jnp.zeros(input_tokens.shape + (8,))
    )
    strategy.target_logprobs = lambda output, targets: jnp.full(targets.shape, -2.0)
    student = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    it = train_distill._offline_grpo_batches(config, strategy, student, iter(batches))

    first_epoch = [next(it) for _ in range(2)]
    for i, b in enumerate(first_epoch):
      np.testing.assert_array_equal(np.asarray(b["inputs"]), np.full((2, 3), i))
      np.testing.assert_allclose(np.asarray(b["old_logprobs"]), np.full((2, 3), -2.0))
    np.testing.assert_allclose(np.asarray(first_epoch[0]["advantages"]), [[1.0] * 3, [-1.0] * 3])
    np.testing.assert_allclose(np.asarray(first_epoch[1]["advantages"]), [[0.5] * 3, [-0.5] * 3])
    second_epoch = sorted(int(next(it)["inputs"][0, 0]) for _ in range(2))
    self.assertEqual(second_epoch, [0, 1])  # Only the cached batches are replayed.

    large_batch = [
        {
            "inputs": jnp.zeros((8, 3), jnp.int32),
            "inputs_position": jnp.tile(jnp.arange(3), (8, 1)),
            "targets": jnp.ones((8, 3), jnp.int32),
        }
    ]
    with self.assertRaisesRegex(ValueError, r"at least one yielded batch \(8\)"):
      train_distill._offline_grpo_batches(config, strategy, student, iter(large_batch))

  def test_offline_grpo_fast_forward_matches_step_by_step_without_device_transfer(self):
    """fast_forward matches step-by-step replay across epochs without invoking _host_to_global."""
    adv_path = os.path.join(self.test_dir, "adv_ff.npy")
    np.save(adv_path, np.array([1.0, -1.0, 0.5, -0.5, 0.25, -0.25], np.float32))  # 3 batches of 2.
    config = mock.Mock(distill_offline_grpo_advantages_path=adv_path, global_batch_size_to_load=2, data_shuffle_seed=7)
    batches = [
        {
            "inputs": jnp.full((2, 3), i, jnp.int32),
            "inputs_position": jnp.tile(jnp.arange(3), (2, 1)),
            "targets": jnp.full((2, 3), i + 1, jnp.int32),
        }
        for i in range(3)
    ]
    strategy = mock.Mock()
    strategy.student_forward_fn = lambda model, input_tokens, **kwargs: distillation_utils.DistillationForwardOutput(
        logits=jnp.zeros(input_tokens.shape + (8,))
    )
    strategy.target_logprobs = lambda output, targets: jnp.full(targets.shape, -1.5)
    student = nnx.Linear(2, 2, rngs=nnx.Rngs(0))

    ref_it = train_distill._offline_grpo_batches(config, strategy, student, iter(batches))
    ref_seq = [int(next(ref_it)["inputs"][0, 0]) for _ in range(10)]

    for skip_steps in (0, 1, 3, 5, 7):
      with self.subTest(skip_steps=skip_steps):
        it = train_distill._offline_grpo_batches(config, strategy, student, iter(batches))
        with mock.patch.object(train_distill, "_host_to_global", wraps=train_distill._host_to_global) as mock_h2g:
          it.fast_forward(skip_steps)
          self.assertEqual(mock_h2g.call_count, 0)
        got = [int(next(it)["inputs"][0, 0]) for _ in range(10 - skip_steps)]
        self.assertEqual(got, ref_seq[skip_steps:])

  def test_offline_grpo_batches_restores_train_mode_and_validates_inputs(self):
    """0-D advantages and exhausted iterators raise ValueError and restore student_model.train()."""
    scalar_adv_path = os.path.join(self.test_dir, "scalar_adv.npy")
    np.save(scalar_adv_path, np.array(1.0, np.float32))
    config = mock.Mock(
        distill_offline_grpo_advantages_path=scalar_adv_path, global_batch_size_to_load=2, data_shuffle_seed=0
    )
    strategy = mock.Mock()
    student = nnx.Dropout(rate=0.1, deterministic=False, rngs=nnx.Rngs(0))
    with self.subTest(name="scalar_advantages"):
      with self.assertRaisesRegex(ValueError, "1-D vector"):
        train_distill._offline_grpo_batches(config, strategy, student, iter([]))

    adv_path = os.path.join(self.test_dir, "adv_short.npy")
    np.save(adv_path, np.array([1.0, -1.0, 0.5, -0.5], np.float32))
    config.distill_offline_grpo_advantages_path = adv_path
    with self.subTest(name="short_iterator_restores_train_mode"):
      with self.assertRaisesRegex(ValueError, "exhausted after 0 of 2 batches"):
        train_distill._offline_grpo_batches(config, strategy, student, iter([]))
      self.assertFalse(student.deterministic)

  def test_offline_grpo_batches_uses_yielded_microbatch_size(self):
    """When Tunix grad-accum yields micro-batches smaller than global_batch_size_to_load, advantages stay aligned."""
    adv_path = os.path.join(self.test_dir, "adv_ga.npy")
    advantages = np.array([1.0, -1.0, 0.5, -0.5, 0.25, -0.25], np.float32)
    np.save(adv_path, advantages)
    # Simulate global_batch_size_to_load=4 with gradient_accumulation_steps=2 yielding 3 micro-batches of 2.
    config = mock.Mock(
        distill_offline_grpo_advantages_path=adv_path,
        global_batch_size_to_load=4,
        data_shuffle_seed=0,
    )
    batches = [
        {
            "inputs": jnp.full((2, 3), i, jnp.int32),
            "inputs_position": jnp.tile(jnp.arange(3), (2, 1)),
            "targets": jnp.full((2, 3), i + 1, jnp.int32),
        }
        for i in range(3)
    ]
    strategy = mock.Mock()
    strategy.student_forward_fn = lambda model, input_tokens, **kwargs: distillation_utils.DistillationForwardOutput(
        logits=jnp.zeros(input_tokens.shape + (8,))
    )
    strategy.target_logprobs = lambda output, targets: jnp.full(targets.shape, -1.5)
    student = nnx.Linear(2, 2, rngs=nnx.Rngs(0))

    replay_iter = train_distill._offline_grpo_batches(config, strategy, student, iter(batches))
    got_advs = [np.asarray(next(replay_iter)["advantages"])[:, 0] for _ in range(3)]
    np.testing.assert_allclose(np.concatenate(got_advs), advantages)

  def test_offline_grpo_multihost_helpers(self):
    """Verifies deduplicated addressable-shard transfer and multi-host advantage indexing."""
    dev_a, dev_b, dev_c, dev_d = mock.Mock(name="d0"), mock.Mock(name="d1"), mock.Mock(name="d2"), mock.Mock(name="d3")
    # 2 hosts (global_batch=4, local_batch=2): host 1 owns global rows [2:4] across 4 local devices (2-way replicated).
    indices_map = {
        dev_a: (slice(2, 3), slice(None)),
        dev_b: (slice(2, 3), slice(None)),
        dev_c: (slice(3, 4), slice(None)),
        dev_d: (slice(3, 4), slice(None)),
    }
    fake_sharding = mock.Mock(
        is_fully_addressable=False,
        addressable_devices=[dev_a, dev_b, dev_c, dev_d],
        addressable_devices_indices_map=mock.Mock(return_value=indices_map),
    )
    row2 = jnp.array([[20, 21, 22]], jnp.int32)
    row3 = jnp.array([[30, 31, 32]], jnp.int32)
    # Intentionally pass shards out of ascending row order and duplicated across replicated devices.
    fake_arr = mock.Mock(
        is_fully_addressable=False,
        shape=(4, 3),
        sharding=fake_sharding,
        addressable_shards=[
            mock.Mock(device=dev_c, index=(slice(3, 4), slice(None)), data=row3),
            mock.Mock(device=dev_a, index=(slice(2, 3), slice(None)), data=row2),
            mock.Mock(device=dev_d, index=(slice(3, 4), slice(None)), data=row3),
            mock.Mock(device=dev_b, index=(slice(2, 3), slice(None)), data=row2),
        ],
    )
    host_np = train_distill._addressable_to_host(fake_arr)  # pylint: disable=protected-access
    np.testing.assert_array_equal(host_np, [[20, 21, 22], [30, 31, 32]])

    with (
        mock.patch.object(jax, "device_put", side_effect=lambda x, d: (np.asarray(x), d)),
        mock.patch.object(jax, "make_array_from_single_device_arrays", return_value="global_arr") as mock_make,
    ):
      out = train_distill._host_to_global(host_np, (4, 3), fake_sharding)  # pylint: disable=protected-access
      self.assertEqual(out, "global_arr")
      self.assertEqual(mock_make.call_args[0][0], (4, 3))
      self.assertIs(mock_make.call_args[0][1], fake_sharding)
      placed_shards = mock_make.call_args[0][2]
      self.assertEqual(len(placed_shards), 4)
      np.testing.assert_array_equal(placed_shards[0][0], [[20, 21, 22]])
      np.testing.assert_array_equal(placed_shards[1][0], [[20, 21, 22]])
      np.testing.assert_array_equal(placed_shards[2][0], [[30, 31, 32]])
      np.testing.assert_array_equal(placed_shards[3][0], [[30, 31, 32]])

    # Single-shard HF dataset on 2 hosts: split_dataset_by_node interleaves rows round-robin (host 1 -> 1, 3, ...).
    rr_iter = mock.Mock(
        dataloader=mock.Mock(_data_source=mock.Mock(dataloading_host_index=1, dataset=mock.Mock(num_shards=1)))
    )
    rr_indices = train_distill._host_advantage_indices(  # pylint: disable=protected-access
        rr_iter, 8, batch_idx=1, global_batch=4, local_batch=2
    )
    np.testing.assert_array_equal(rr_indices, [5, 7])
    # HF dataset with num_shards == num_hosts and uneven remainder (9 items across 2 hosts -> host 1 starts at 5).
    contig_iter = mock.Mock(
        dataloader=mock.Mock(_data_source=mock.Mock(dataloading_host_index=1, dataset=mock.Mock(num_shards=2)))
    )
    contig_indices = train_distill._host_advantage_indices(  # pylint: disable=protected-access
        contig_iter, 9, batch_idx=1, global_batch=4, local_batch=2
    )
    np.testing.assert_array_equal(contig_indices, [7, 8])
    # Default non-elastic Grain shards round-robin across hosts.
    grain_iter = mock.Mock(dataloader=mock.Mock(_data_source=mock.Mock(dataloading_host_index=1, dataset=None)))
    grain_rr = train_distill._host_advantage_indices(  # pylint: disable=protected-access
        grain_iter,
        9,
        batch_idx=1,
        global_batch=4,
        local_batch=2,
        config=SimpleNamespace(dataset_type="grain", grain_use_elastic_iterator=False),
    )
    np.testing.assert_array_equal(grain_rr, [5, 7])
    # Elastic Grain with packing=False shards round-robin across hosts (shard_index::shard_count).
    grain_elastic = train_distill._host_advantage_indices(  # pylint: disable=protected-access
        grain_iter,
        9,
        batch_idx=1,
        global_batch=4,
        local_batch=2,
        config=SimpleNamespace(
            dataset_type="grain",
            grain_file_type="arrayrecord",
            grain_use_elastic_iterator=True,
            grain_elastic_num_shards=0,
        ),
    )
    np.testing.assert_array_equal(grain_elastic, [5, 7])
    # olmo_grain uses ShardOptions(drop_remainder=True) -> host_idx * (num_advantages // num_hosts).
    olmo_grain = train_distill._host_advantage_indices(  # pylint: disable=protected-access
        grain_iter,
        9,
        batch_idx=1,
        global_batch=4,
        local_batch=2,
        config=SimpleNamespace(dataset_type="olmo_grain", grain_use_elastic_iterator=False),
    )
    np.testing.assert_array_equal(olmo_grain, [6, 7])
    # Unsupported multi-host dataset_type / grain_file_type / mixture / elastic virtual shards are rejected.
    for label, bad_cfg, pattern in [
        ("tfds", SimpleNamespace(dataset_type="tfds"), "does not support dataset_type='tfds'"),
        (
            "grain_tfrecord",
            SimpleNamespace(dataset_type="grain", grain_file_type="tfrecord"),
            "only supports grain_file_type='arrayrecord'",
        ),
        (
            "grain_parquet",
            SimpleNamespace(dataset_type="grain", grain_file_type="parquet"),
            "only supports grain_file_type='arrayrecord'",
        ),
        (
            "grain_mixture",
            SimpleNamespace(dataset_type="grain", grain_file_type="arrayrecord", grain_train_files="a;b"),
            "does not support Grain dataset mixtures",
        ),
        (
            "grain_elastic_virtual_shards",
            SimpleNamespace(
                dataset_type="grain",
                grain_file_type="arrayrecord",
                grain_use_elastic_iterator=True,
                grain_elastic_num_shards=4,
            ),
            "grain_elastic_num_shards=0",
        ),
    ]:
      with self.subTest(case=label):
        with self.assertRaisesRegex(ValueError, pattern):
          train_distill._host_advantage_indices(  # pylint: disable=protected-access
              grain_iter, 9, batch_idx=1, global_batch=4, local_batch=2, config=bad_cfg
          )
    # Multi-shard HF with num_shards != 1 and != num_hosts is rejected rather than silently misaligned.
    bad_hf_iter = mock.Mock(
        dataloader=mock.Mock(_data_source=mock.Mock(dataloading_host_index=1, dataset=mock.Mock(num_shards=4)))
    )
    with self.assertRaisesRegex(ValueError, "1 or num_hosts"):
      train_distill._host_advantage_indices(  # pylint: disable=protected-access
          bad_hf_iter, 8, batch_idx=1, global_batch=4, local_batch=2
      )

  def test_offline_grpo_prepare_inputs_and_train_step_forward_to_strategy(self):
    """Verifies _prepare_inputs preserves GRPO fields and _train_step forwards them to strategy.compute_loss."""

    class _DummyLinear(nnx.Module):

      def __init__(self):
        self.linear = nnx.Linear(2, 2, rngs=nnx.Rngs(0))

      def __call__(self, x):
        return self.linear(x)

    student = _DummyLinear()
    teacher = _DummyLinear()
    bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)
    opt = nnx.Optimizer(student, optax.sgd(0.1), wrt=nnx.Param)
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = nnx.Param
    trainer._tunix_expects_grad_norm = False

    old_lp = jnp.array([[-0.5, -0.2]], dtype=jnp.float32)
    adv = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
    # pylint: disable=unexpected-keyword-arg
    raw_input = distillation_utils.MaxTextTrainingInput(
        input_tokens=jnp.ones((1, 2), dtype=jnp.float32),
        input_mask=jnp.ones((1, 2), dtype=jnp.bool_),
        targets=jnp.array([[0, 1]], dtype=jnp.int32),
        old_logprobs=old_lp,
        advantages=adv,
    )
    prepared = trainer._prepare_inputs(raw_input)
    np.testing.assert_array_equal(prepared.old_logprobs, old_lp)
    np.testing.assert_array_equal(prepared.advantages, adv)

    trainer.gen_model_input_fn = lambda b: {
        "input_tokens": b.input_tokens,
        "positions": b.positions,
        "attention_mask": b.input_mask,
        "decoder_segment_ids": b.decoder_segment_ids,
        "targets": b.targets,
        "targets_segmentation": b.targets_segmentation,
        "old_logprobs": b.old_logprobs,
        "advantages": b.advantages,
    }
    trainer.strategy.student_forward_fn.side_effect = lambda model, **kw: model(kw["input_tokens"])
    trainer.strategy.teacher_forward_fn.side_effect = lambda model, **kw: model(kw["input_tokens"])
    trainer.strategy.create_labels.return_value = "labels"
    received_kwargs = {}

    def _fake_compute_loss(s_out, t_out, labels, step=None, **kw):
      del t_out, labels, step
      received_kwargs.update(kw)
      return jnp.sum(s_out), {"distill/grpo_policy_loss": (jnp.array(0.0), jnp.array(1.0))}

    trainer.strategy.compute_loss.side_effect = _fake_compute_loss
    trainer._train_step(bundle, opt, None, prepared)
    self.assertIn("old_logprobs", received_kwargs)
    self.assertIn("advantages", received_kwargs)
    np.testing.assert_array_equal(received_kwargs["old_logprobs"], old_lp)
    np.testing.assert_array_equal(received_kwargs["advantages"], adv)

  def test_train_distill_offline_grpo_caches_step0_before_restore_and_fast_forwards(self):
    """_train_distill_impl reads step-0 data with checkpointing off, caches before restore, and fast-forwards."""
    call_order = []
    student_cfg = mock.Mock()
    student_cfg.mesh_axes = ("data",)
    student_cfg.logical_axis_rules = []
    student_cfg.load_parameters_path = "gs://student"
    student_cfg.student_params_to_update = []
    student_cfg.distill_weights_copy_map = {}
    student_cfg.distill_student_weights_share_map = {}
    student_cfg.distill_share_frozen_teacher_weights = False
    student_cfg.distill_save_trainable_params_only = False
    student_cfg.distill_offline_grpo_advantages_path = "/tmp/adv.npy"
    student_cfg.packing = False
    student_cfg.enable_data_shuffling = False
    student_cfg.dataset_type = "olmo_grain"
    student_cfg.steps = 10
    student_cfg.gradient_accumulation_steps = 2
    student_cfg.eval_interval = 0
    student_cfg.learn_to_init_mode = False
    student_cfg.save_checkpoint_on_completion = False
    student_cfg.enable_goodput_recording = False
    student_cfg.get_keys.return_value = {}
    iter_cfg_no_ckpt = mock.Mock(name="iter_cfg_no_ckpt")
    student_cfg.replace.return_value = iter_cfg_no_ckpt

    teacher_cfg = mock.Mock()
    teacher_cfg.load_parameters_path = "gs://teacher"

    mock_student = mock.Mock()
    mock_teacher = mock.Mock()
    mock_cached_iter = mock.Mock()
    mock_cached_iter.fast_forward.side_effect = lambda steps: call_order.append(("fast_forward", steps))
    mock_trainer = mock.Mock()
    mock_trainer._train_steps = 3
    mock_trainer.iter_steps = 6
    mock_trainer.setup_checkpoint_manager_and_restore.side_effect = lambda it, cfg: call_order.append(
        ("restore", it, cfg)
    )
    mock_trainer.with_gen_model_input_fn.return_value = mock_trainer

    def _fake_cache(cfg, strategy, model, raw_it):
      del cfg, strategy, model, raw_it
      call_order.append(("cache",))
      return mock_cached_iter

    with (
        mock.patch.object(train_distill.maxtext_utils, "create_device_mesh", return_value=np.array(jax.devices()[:1])),
        mock.patch.object(train_distill, "validate_config"),
        mock.patch.object(train_distill, "get_maxtext_model", side_effect=[mock_teacher, mock_student]),
        mock.patch.object(train_distill.lti_utils, "prepare_student_weights"),
        mock.patch.object(train_distill.quantizations, "apply_initial_weight_sparsity"),
        mock.patch.object(
            train_distill, "build_training_components", return_value=(mock.Mock(), mock.Mock(), mock.Mock())
        ),
        mock.patch.object(train_distill, "MaxTextDistillationTrainer", return_value=mock_trainer),
        mock.patch.object(
            train_distill.input_pipeline_interface, "create_data_iterator", return_value=(mock.Mock(), None)
        ) as mock_create_iter,
        mock.patch.object(train_distill, "_offline_grpo_batches", side_effect=_fake_cache),
    ):
      train_distill._train_distill_impl(student_cfg, teacher_cfg, is_offline=False)

    student_cfg.replace.assert_called_once_with(enable_checkpointing=False)
    mock_create_iter.assert_called_once_with(iter_cfg_no_ckpt, mock.ANY)
    self.assertEqual(call_order, [("cache",), ("restore", None, student_cfg), ("fast_forward", 6)])

  def test_kl_soft_stop_monitor(self):
    """Verifies windowing, relative-improvement patience, and min_step gating of the KL soft stop."""
    monitor = distillation_utils.KLSoftStopMonitor(window=2, patience=2, rel_tol=0.1, min_step=6, metric="raw_kl")
    # Step 4 (0.98) improves by 2% (< 10%) before min_step=6: advances best without counting as bad.
    # Step 6 (0.50) improves by 49%; steps 8 and 10 improve by < 10% and trigger SOFT_STOP at step 10.
    window_kls = [1.0, 0.98, 0.5, 0.49, 0.48]
    records = []
    for w, kl in enumerate(window_kls):
      self.assertIsNone(monitor.update(2 * w + 1, kl, 2.0))
      records.append(monitor.update(2 * w + 2, kl, 2.0))
    statuses = [(r["step"], r["bad_windows"], r["status"]) for r in records]
    self.assertEqual(
        statuses, [(2, 0, "CONTINUE"), (4, 0, "CONTINUE"), (6, 0, "CONTINUE"), (8, 1, "CONTINUE"), (10, 2, "SOFT_STOP")]
    )
    self.assertAlmostEqual(records[1]["best_indicator"], 0.98)
    self.assertAlmostEqual(records[-1]["best_indicator"], 0.5)
    self.assertEqual(records[-1]["best_step"], 6)
    self.assertAlmostEqual(records[0]["norm_kl"], 0.5)
    self.assertTrue(monitor.should_stop)

  def test_kl_soft_stop_monitor_cumulative_improvement_and_nan_guard(self):
    """Non-ratcheting best_indicator lets cumulative progress reset patience; NaN never poisons best."""
    monitor = distillation_utils.KLSoftStopMonitor(window=1, patience=2, rel_tol=0.1, min_step=2, metric="raw_kl")
    self.assertEqual(monitor.update(1, 1.0, 2.0)["best_indicator"], 1.0)
    # 6% drop (< 10%) -> bad window 1, best stays 1.0.
    r2 = monitor.update(2, 0.94, 2.0)
    self.assertEqual(r2["bad_windows"], 1)
    self.assertAlmostEqual(r2["best_indicator"], 1.0)
    # Another 6% drop -> cumulative 12% vs best 1.0 resets bad_windows and advances best.
    r3 = monitor.update(3, 0.88, 2.0)
    self.assertEqual(r3["bad_windows"], 0)
    self.assertAlmostEqual(r3["best_indicator"], 0.88)
    # Non-finite indicator counts as a bad window without overwriting best_indicator.
    r4 = monitor.update(4, float("nan"), 2.0)
    self.assertEqual(r4["bad_windows"], 1)
    self.assertAlmostEqual(r4["best_indicator"], 0.88)

  def test_kl_soft_stop_monitor_norm_kl_and_validation(self):
    """norm_kl divides by teacher NLL; improving window resets patience; invalid args raise ValueError."""
    monitor = distillation_utils.KLSoftStopMonitor(window=1, patience=2, rel_tol=0.1, min_step=0, metric="norm_kl")
    self.assertAlmostEqual(monitor.update(1, 1.0, 2.0)["indicator"], 0.5)
    self.assertEqual(monitor.update(2, 1.0, 2.0)["bad_windows"], 1)
    # Same KL but a harder batch for the teacher: norm_kl improves by 50%.
    self.assertEqual(monitor.update(3, 1.0, 4.0)["bad_windows"], 0)
    self.assertFalse(monitor.should_stop)
    with self.assertRaisesRegex(ValueError, "1-based positive"):
      monitor.update(0, 1.0, 2.0)
    invalid_cases = [
        ("metric", {"window": 1, "patience": 1, "rel_tol": 0.0, "min_step": 0, "metric": "bogus"}, "metric"),
        ("window", {"window": 0, "patience": 1, "rel_tol": 0.0, "min_step": 0, "metric": "raw_kl"}, "window"),
        ("patience", {"window": 1, "patience": 0, "rel_tol": 0.0, "min_step": 0, "metric": "raw_kl"}, "patience"),
        ("rel_tol", {"window": 1, "patience": 1, "rel_tol": -0.1, "min_step": 0, "metric": "raw_kl"}, "rel_tol"),
        ("min_step", {"window": 1, "patience": 1, "rel_tol": 0.0, "min_step": -1, "metric": "raw_kl"}, "min_step"),
    ]
    for name, kwargs, pattern in invalid_cases:
      with self.subTest(name=name):
        with self.assertRaisesRegex(ValueError, pattern):
          distillation_utils.KLSoftStopMonitor(**kwargs)

  def test_kl_soft_stop_config_validation(self):
    """distill_kl_early_stop_* rejects offline_data_dir and invalid ranges on MaxTextConfig and RLConfig."""
    config_path = get_test_config_path()
    with self.subTest(name="maxtext_offline_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_kl_early_stop_enable"):
        pyconfig.initialize(
            [
                "train_distill.py",
                config_path,
                "skip_jax_distributed_system=True",
                "distill_kl_early_stop_enable=True",
                "offline_data_dir=/tmp/offline",
            ]
        )
    with self.subTest(name="maxtext_bad_window_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_kl_early_stop_window"):
        pyconfig.initialize(
            [
                "train_distill.py",
                config_path,
                "skip_jax_distributed_system=True",
                "distill_kl_early_stop_window=0",
            ]
        )
    with self.subTest(name="rl_config_offline_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_kl_early_stop_enable"):
        config_types.RLConfig(
            run_name="rl_kl_stop_test",
            model_name="qwen3-4b",
            distill_kl_early_stop_enable=True,
            offline_data_dir="/tmp/offline",
        )

  def test_post_process_train_step_kl_soft_stop(self):
    """The trainer feeds the monitor once per optimizer step and stops the train iterator when it fires."""
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer._buffered_train_metrics = mock.Mock(additional_metrics={})
    trainer.config = mock.Mock()
    trainer.config.get_with_default.return_value = 2  # gradient_accumulation_steps
    trainer.kl_soft_stop = distillation_utils.KLSoftStopMonitor(
        window=1, patience=1, rel_tol=0.5, min_step=0, metric="raw_kl"
    )
    trainer.kl_soft_stop_output_dir = self.test_dir
    trainer._kl_soft_stop_micro_kls = []
    trainer._kl_soft_stop_micro_nlls = []
    batch = {"inputs": np.array([[1]]), "inputs_position": np.array([[0]]), "targets": np.array([[2]])}
    trainer.train_iterator = distillation_utils.MaxTextToTunixIterator(iter([batch] * 100), max_steps=100)
    for _ in range(6):
      next(trainer.train_iterator)
    # Micro-step 1 has KL=1.0, micro-step 2 has KL=3.0 -> optimizer step 1 averages to 2.0.
    # Step 2 averages to 2.0 (no improvement) -> stop.
    micro_aux = [
        {
            distillation_utils.METRIC_KL_DIV_T1: (jnp.array(1.0), jnp.array(1.0)),
            distillation_utils.METRIC_TEACHER_LOSS: (jnp.array(4.0), jnp.array(2.0)),
        },
        {
            distillation_utils.METRIC_KL_DIV_T1: (jnp.array(3.0), jnp.array(1.0)),
            distillation_utils.METRIC_TEACHER_LOSS: (jnp.array(4.0), jnp.array(2.0)),
        },
    ]
    for iter_steps in (1, 2, 3, 4):
      trainer._iter_steps = iter_steps
      trainer._post_process_train_step(micro_aux[(iter_steps - 1) % 2])
    self.assertTrue(trainer.kl_soft_stop.should_stop)
    self.assertEqual(trainer.train_iterator.max_steps, 6)
    with self.assertRaises(StopIteration):
      next(trainer.train_iterator)
    history = (epath.Path(self.test_dir) / "kl_soft_stop_history.jsonl").read_text().splitlines()
    self.assertEqual([json.loads(line)["step"] for line in history], [1, 2])
    self.assertAlmostEqual(json.loads(history[0])["mean_kl"], 2.0)
    self.assertEqual(json.loads(history[-1])["status"], "SOFT_STOP")

  def test_prepare_inputs_logic(self):
    """Verifies the filtering in the custom trainer."""
    # 1. Initialize Trainer (bypass init)
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)

    # Setup mocks
    trainer._mode = "train"
    trainer.strategy = mock.Mock()
    trainer.teacher_model = mock.Mock()
    trainer.model = mock.Mock()
    trainer.gen_model_input_fn = lambda x: {"inputs": {"some_key": "some_val"}}
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    # 2. Setup Input
    # pylint: disable=unexpected-keyword-arg
    input_data = distillation_utils.MaxTextTrainingInput(
        input_tokens=jnp.array([[1]]),
        input_mask=jnp.array([[True]]),
        positions=jnp.array([[0]]),
        targets=jnp.array([[1]]),
    )

    # 4. Run
    _ = trainer._prepare_inputs(input_data)

    # 5. Verify
    trainer.strategy.get_teacher_outputs.assert_not_called()

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.optax.global_norm")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.tree.map")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.update")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.merge")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.split")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.value_and_grad")
  def test_train_step_skips_teacher_forward_when_output_present(
      self, mock_value_and_grad, mock_split, mock_merge, mock_update, mock_tree_map, mock_global_norm
  ):
    """Verifies teacher forward is skipped when model_output is already in the batch."""
    # 1. Initialize Trainer
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    # 2. Setup Batch WITH teacher_output
    mock_batch = {
        "input_tokens": mock.Mock(),
        "positions": mock.Mock(),
        "attention_mask": mock.Mock(),
        "decoder_segment_ids": mock.Mock(),
        "targets": mock.Mock(),
        "teacher_output": mock.Mock(),  # Present!
    }
    trainer.gen_model_input_fn = mock.Mock(return_value=mock_batch)

    # 3. Setup Models & Inputs
    teacher_model, student_model = mock.Mock(), mock.Mock()
    model_bundle = train_distill.ModelBundle(teacher_model=teacher_model, student_model=student_model)
    optimizer, inputs = mock.Mock(), mock.Mock()

    # 4. Configure nnx.split/merge/update mocks
    mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest = mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()
    mock_split.return_value = (mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest)

    # 5. Configure mocked jax.value_and_grad
    # _train_step uses: (loss, (aux, new_rest)), grads = grad_fn(diff_params, frozen_params, rest)
    mock_loss, mock_aux, mock_grads = mock.Mock(), {}, mock.Mock()
    mock_grad_fn = mock.Mock(return_value=((mock_loss, (mock_aux, mock.Mock())), mock_grads))
    mock_value_and_grad.return_value = mock_grad_fn
    mock_global_norm.return_value = mock.Mock()
    trainer.strategy.compute_loss.return_value = (mock.Mock(), {})

    # 6. Execute outer function & trigger inner loss_wrapper_pure
    trainer._train_step(model_bundle, optimizer, None, inputs)
    loss_wrapper = mock_value_and_grad.call_args[0][0]
    # loss_wrapper_pure signature is (diff_params, frozen_params, rest), not (student, teacher, batch)
    loss_wrapper(mock_diff_params, mock_frozen_params, mock_rest)

    # 7. Assertions
    trainer.strategy.teacher_forward_fn.assert_not_called()
    trainer.strategy.student_forward_fn.assert_called_once_with(
        model=mock.ANY,  # local_student from nnx.merge, not the original student_model
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        decoder_target_tokens=mock_batch.get("targets", None),
        decoder_target_mask=mock_batch.get("targets_segmentation", None),
        cache=None,
    )

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.optax.global_norm")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.tree.map")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.update")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.merge")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.split")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.value_and_grad")
  def test_train_step_calls_teacher_forward_when_output_missing(
      self, mock_value_and_grad, mock_split, mock_merge, mock_update, mock_tree_map, mock_global_norm
  ):
    """Verifies teacher forward is called when model_output is missing from the batch."""
    # 1. Initialize Trainer
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    # 2. Setup Batch WITHOUT teacher_output
    mock_batch = {
        "input_tokens": mock.Mock(),
        "positions": mock.Mock(),
        "attention_mask": mock.Mock(),
        "decoder_segment_ids": mock.Mock(),
        "targets": mock.Mock(),
        # teacher_output is purposely missing here
    }
    trainer.gen_model_input_fn = mock.Mock(return_value=mock_batch)

    # 3. Setup Models & Inputs
    teacher_model, student_model = mock.Mock(), mock.Mock()
    model_bundle = train_distill.ModelBundle(teacher_model=teacher_model, student_model=student_model)
    optimizer, inputs = mock.Mock(), mock.Mock()

    # 4. Configure nnx.split/merge/update mocks
    mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest = mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()
    mock_split.return_value = (mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest)

    # 5. Configure mocked jax.value_and_grad
    # _train_step uses: (loss, (aux, new_rest)), grads = grad_fn(diff_params, frozen_params, rest)
    mock_loss, mock_aux, mock_grads = mock.Mock(), {}, mock.Mock()
    mock_grad_fn = mock.Mock(return_value=((mock_loss, (mock_aux, mock.Mock())), mock_grads))
    mock_value_and_grad.return_value = mock_grad_fn
    mock_gn = mock.Mock()
    mock_global_norm.return_value = mock_gn
    trainer.strategy.compute_loss.return_value = (mock.Mock(), {})

    # 6. Execute outer function & trigger inner loss_wrapper_pure
    train_step_out = trainer._train_step(model_bundle, optimizer, None, inputs)
    loss_wrapper = mock_value_and_grad.call_args[0][0]
    # loss_wrapper_pure signature is (diff_params, frozen_params, rest), not (student, teacher, batch)
    loss_wrapper(mock_diff_params, mock_frozen_params, mock_rest)

    # 7. Assertions
    # Teacher forward is called OUTSIDE value_and_grad in _train_step
    trainer.strategy.teacher_forward_fn.assert_called_once_with(
        model=teacher_model,
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        decoder_target_tokens=mock_batch.get("targets", None),
        cache=None,
        decoder_target_mask=None,
    )

    # Student forward is called INSIDE loss_wrapper_pure via nnx.merge'd local_student
    trainer.strategy.student_forward_fn.assert_called_once_with(
        model=mock.ANY,  # local_student from nnx.merge, not the original student_model
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        decoder_target_tokens=mock_batch.get("targets", None),
        cache=None,
        decoder_target_mask=None,
    )

    # Verify loss computation and optimizer update
    trainer.strategy.create_labels.assert_called_once_with(mock_batch["targets"], targets_segmentation=None)
    trainer.strategy.compute_loss.assert_called_once()
    optimizer.update.assert_called_once_with(student_model, mock_grads)

    # Verify the final returns match what grad_fn produced
    self.assertEqual(train_step_out[0], mock_loss)
    if len(train_step_out) > 2:
      self.assertEqual(train_step_out[2], mock_gn)
    elif "distill/grad_norm" in train_step_out[1]:
      self.assertEqual(train_step_out[1]["distill/grad_norm"], mock_gn)

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.optax.global_norm")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.tree.map")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.update")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.merge")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.nnx.split")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.jax.value_and_grad")
  def test_train_step_passes_targets_segmentation(
      self, mock_value_and_grad, mock_split, mock_merge, mock_update, mock_tree_map, mock_global_norm
  ):
    """Verifies strategy callbacks receive decoder_target_tokens and decoder_target_mask."""
    # 1. Initialize Trainer
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    # 2. Setup Batch WITH targets_segmentation
    mock_targets_segmentation = jnp.array([[1, 1, 0]])
    mock_batch = {
        "input_tokens": mock.Mock(),
        "positions": mock.Mock(),
        "attention_mask": mock.Mock(),
        "decoder_segment_ids": mock.Mock(),
        "targets": mock.Mock(),
        "targets_segmentation": mock_targets_segmentation,
    }
    trainer.gen_model_input_fn = mock.Mock(return_value=mock_batch)

    # 3. Setup Models & Inputs
    teacher_model, student_model = mock.Mock(), mock.Mock()
    model_bundle = train_distill.ModelBundle(teacher_model=teacher_model, student_model=student_model)
    optimizer, inputs = mock.Mock(), mock.Mock()

    # 4. Configure nnx.split/merge/update mocks
    mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest = mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()
    mock_split.return_value = (mock_graphdef, mock_diff_params, mock_frozen_params, mock_rest)

    # 5. Configure mocked jax.value_and_grad
    # _train_step uses: (loss, (aux, new_rest)), grads = grad_fn(diff_params, frozen_params, rest)
    mock_grad_fn = mock.Mock(return_value=((mock.Mock(), ({}, mock.Mock())), mock.Mock()))
    mock_value_and_grad.return_value = mock_grad_fn
    mock_global_norm.return_value = mock.Mock()
    trainer.strategy.compute_loss.return_value = (mock.Mock(), {})

    # 6. Execute outer function & trigger inner loss_wrapper_pure
    trainer._train_step(model_bundle, optimizer, None, inputs)
    loss_wrapper = mock_value_and_grad.call_args[0][0]
    # loss_wrapper_pure signature is (diff_params, frozen_params, rest), not (student, teacher, batch)
    loss_wrapper(mock_diff_params, mock_frozen_params, mock_rest)

    # 7. Assertions
    trainer.strategy.create_labels.assert_called_once_with(
        mock_batch["targets"], targets_segmentation=mock_targets_segmentation
    )
    # Student forward is called INSIDE loss_wrapper_pure via nnx.merge'd local_student
    trainer.strategy.student_forward_fn.assert_called_once_with(
        model=mock.ANY,  # local_student from nnx.merge, not the original student_model
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        decoder_target_tokens=mock_batch["targets"],
        decoder_target_mask=mock_targets_segmentation,
        cache=None,
    )
    # Teacher forward is called OUTSIDE value_and_grad in _train_step
    trainer.strategy.teacher_forward_fn.assert_called_once_with(
        model=teacher_model,
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        decoder_target_tokens=mock_batch["targets"],
        decoder_target_mask=mock_targets_segmentation,
        cache=None,
    )

  def test_optimizer_factory(self):
    """Verifies the optimizer factory injects hyperparams and handles configs."""
    config = pyconfig.initialize(
        ["", get_test_config_path()],
        base_output_directory=self.test_dir,
        run_name="optimizer_factory_test",
        learning_rate=1e-3,
        opt_type="adamw",
        adam_b1=0.9,
        adam_b2=0.99,
        adam_eps=1e-8,
        adam_eps_root=0.0,
        adam_weight_decay=0.0,
        mu_dtype="float32",
        gradient_clipping_threshold=1.0,
        warmup_steps_fraction=0.1,
        learning_rate_final_fraction=0.1,
    )

    # 1. Test Valid Creation
    opt = train_distill.get_distillation_optimizer(config, max_train_steps=100)

    # Initialize to check state structure
    params = {"a": jnp.array([0.0])}
    state = opt.init(params)

    # Verify InjectHyperparamsState is the top-level state (required for Tunix logging)
    # Note: When injecting a schedule (callable), optax returns InjectStatefulHyperparamsState
    self.assertTrue(
        isinstance(state, (optax.InjectHyperparamsState, optax.InjectStatefulHyperparamsState)),
        f"State is {type(state)}, expected InjectHyperparamsState or InjectStatefulHyperparamsState",
    )
    self.assertIn("learning_rate", state.hyperparams)

    # 2. Test Muon Rejection
    muon_config = pyconfig.initialize(
        ["", get_test_config_path()],
        base_output_directory=self.test_dir,
        run_name="optimizer_factory_muon_test",
        opt_type="muon",
    )
    with self.assertRaisesRegex(ValueError, "Muon optimizer is not currently supported"):
      train_distill.get_distillation_optimizer(muon_config, max_train_steps=100)

  def test_optimizer_weight_decay_skips_untrainable_params(self):
    """Zero gradients leave weight decay as the only force, which must not reach an UntrainableParam."""
    config = pyconfig.initialize(
        ["", get_test_config_path()],
        base_output_directory=self.test_dir,
        run_name="optimizer_untrainable_test",
        learning_rate=1.0,
        opt_type="adamw",
        adam_weight_decay=0.5,
        gradient_clipping_threshold=0.0,
        warmup_steps_fraction=0.0,
        learning_rate_final_fraction=0.1,
    )
    model = nnx.Dict(kernel=nnx.Param(jnp.ones(3)), bound=UntrainableParam(jnp.ones(3)))
    tx = train_distill.get_distillation_optimizer(config, max_train_steps=100, model=model)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    optimizer.update(model, jax.tree_util.tree_map(jnp.zeros_like, nnx.state(model, nnx.Param)))

    self.assertFalse(jnp.array_equal(model.kernel[...], jnp.ones(3)))
    self.assertTrue(jnp.array_equal(model.bound[...], jnp.ones(3)))

  def test_monitored_strategy(self):
    self._test_monitored_strategy(sft_mode=False, feature_loss_type="cosine")
    self._test_monitored_strategy(sft_mode=False, feature_loss_type="l2")

  def test_monitored_strategy_sft(self):
    self._test_monitored_strategy(sft_mode=True, feature_loss_type="cosine")
    self._test_monitored_strategy(sft_mode=True, feature_loss_type="l2")

  def _test_monitored_strategy(self, *, sft_mode: bool, feature_loss_type: Literal["cosine", "l2"] = "cosine"):
    """Verifies the strategy calculates metrics and returns the correct tuple."""
    strategy = distillation_utils.CombinedDistillationStrategy(
        student_forward_fn=lambda m, **k: None,
        teacher_forward_fn=lambda m, **k: None,
        vocab_size=4,
        temperature=1.0,
        alpha=0.5,
        beta_feature=1.0,
        feature_loss_type=feature_loss_type,
        layer_indices=None,
    )

    # Dummy inputs (batch=1, seq=2, vocab=4)
    # Note: Shapes must align for broadcasting
    student_output = distillation_utils.DistillationForwardOutput(
        logits=jnp.array([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]) * 10,
        out_projection_activations=jnp.ones((32, 1, 1, 8)),
    )
    teacher_output = distillation_utils.DistillationForwardOutput(
        logits=jnp.array([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]) * 10,
        out_projection_activations=jnp.ones((32, 1, 1, 8)),
    )

    # Integer labels (batch=1, seq=2) with every position valid.
    labels = distillation_utils.Labels(targets=jnp.array([[0, 1]], dtype=jnp.int32), mask=jnp.ones((1, 2)))

    # Run calculation
    _, metrics = strategy.compute_loss(student_output, teacher_output, labels)

    # Verify structure
    self.assertIsInstance(metrics, dict)

    # Check keys required for TensorBoard. `distill/kl_div` was renamed
    # to `distill/kl_div_at_T`; `distill/kl_div_T1` is an always-T=1 form.
    expected_keys = [
        "distill/soft_loss",
        "distill/hard_loss",
        "distill/kl_div_at_T",
        "distill/kl_div_T1",
        "distill/teacher_loss",
        "distill/out_proj_feature_loss",
        "distill/moe_lb_loss",
        "distill/total_loss",
        "distill/temperature",
        "distill/alpha",
        "distill/beta_feature",
    ]
    for key in expected_keys:
      self.assertIn(key, metrics)

    # Metrics are now (sum, count) pairs; use the mean for value comparisons.
    def _mean(pair):
      s, c = pair
      c_val = float(c)
      return float(s) / c_val if c_val > 0 else float(s)

    # Since inputs match perfectly, KL and feature loss should be near 0.
    self.assertLess(_mean(metrics["distill/kl_div_at_T"]), 1e-5)
    self.assertLess(_mean(metrics["distill/out_proj_feature_loss"]), 1e-5)

  def verify_strategy_compute_eval_loss(self):
    """Covers MonitoredLogitStrategy.compute_eval_loss."""
    strategy = distillation_utils.CombinedDistillationStrategy(
        student_forward_fn=mock.Mock(),
        teacher_forward_fn=mock.Mock(),
        vocab_size=4,
        # student_config=mock_config,
        temperature=1.0,
        alpha=0.5,
    )
    # Case where feature loss is enabled
    logits = distillation_utils.DistillationForwardOutput(
        logits=jnp.array([[[10.0, 0.0]]]), out_projection_activations=np.ones((32, 1, 1, 8))
    )
    labels = distillation_utils.Labels(targets=jnp.array([[0]], dtype=jnp.int32), mask=jnp.ones((1, 1)))

    loss, aux = strategy.compute_eval_loss(logits, labels)
    self.assertTrue(isinstance(loss, jax.Array))
    self.assertEqual(aux, {})

    # Case where feature loss is disabled.
    logits = distillation_utils.DistillationForwardOutput(
        logits=jnp.array([[[10.0, 0.0]]]), out_projection_activations=None
    )
    labels = distillation_utils.Labels(targets=jnp.array([[0]], dtype=jnp.int32), mask=jnp.ones((1, 1)))

    loss, aux = strategy.compute_eval_loss(logits, labels)
    self.assertTrue(isinstance(loss, jax.Array))
    self.assertEqual(aux, {})

  def test_strategy_ignores_segmentation_zero_tokens(self):
    """Verifies that 0 tokens in targets_segmentation are ignored in loss computation."""
    strategy = distillation_utils.CombinedDistillationStrategy(
        student_forward_fn=mock.Mock(),
        teacher_forward_fn=mock.Mock(),
        vocab_size=4,
        temperature=1.0,
        alpha=0.5,
        pad_id=0,
    )

    # 1. Leverage the targets_segmentation tensor and put a 0 token in between.
    # Token 1 is a delimiter (targets_segmentation = 0).
    targets = jnp.array([[2, 1, 3]])
    targets_segmentation = jnp.array([[1, 0, 1]])

    # 2. Create labels with the zeroed out segment delimiter mask.
    labels = strategy.create_labels(targets, targets_segmentation=targets_segmentation)

    # Student has all predictions incorrect
    s_logits = jnp.array(
        [
            [
                [10.0, -10.0, -10.0, -10.0],
                [-10.0, 10.0, -10.0, -10.0],
                [-10.0, 10.0, -10.0, -10.0],
            ]
        ]  # correct
    )
    student_output = distillation_utils.DistillationForwardOutput(logits=s_logits, out_projection_activations=None)

    # Teacher perfectly predicts the target for Token 0 and Token 2, and class 1 for Token 1
    t_logits = jnp.array([[[-10.0, -10.0, 10.0, -10.0], [10.0, -10.0, -10.0, -10.0], [-10.0, -10.0, -10.0, 10.0]]])
    teacher_output = distillation_utils.DistillationForwardOutput(logits=t_logits, out_projection_activations=None)

    # 3. Call compute_loss()
    _, metrics = strategy.compute_loss(student_output, teacher_output, labels)

    # all tokens are predicted incorrect so the loss should be 10*2 since
    # token at position 1 should be excluded from the loss
    # mean kl_div should also be equal to 20
    def _mean(pair):
      s, c = pair
      c_val = float(c)
      return float(s) / c_val if c_val > 0 else float(s)

    self.assertTrue(19.0 < _mean(metrics["distill/hard_loss"]) < 21.0)
    self.assertTrue(19.0 < _mean(metrics["distill/soft_loss"]) < 21.0)
    self.assertTrue(19.0 < _mean(metrics["distill/kl_div_at_T"]) < 21.0)
    self.assertTrue(_mean(metrics["distill/teacher_loss"]) == 0.0)

  def test_setup_pipeline_grain_enabled(self):
    """Covers setup_checkpoint_manager_and_restore when Grain IS detected."""
    mock_trainer = mock.Mock()
    mock_trainer.checkpoint_manager = mock.Mock()
    # Mock restore returning None (no checkpoint yet)
    mock_trainer.checkpoint_manager.restore_iterator.return_value = None

    mock_trainer.model.student_model = mock.Mock()
    mock_trainer.optimizer = mock.Mock()
    mock_trainer._lora_enabled = False

    mock_iter = mock.Mock()
    mock_iter.save = mock.Mock()  # Has save method

    config = mock.Mock()
    config.dataset_type = "grain"
    config.checkpoint_dir = self.test_dir
    config.distill_save_trainable_params_only = False
    config.distill_skip_optimizer_checkpoint = False

    # Use real options to avoid Orbax validation errors caused by Mocks
    train_config = mock.Mock()
    train_config.get_with_default.return_value = 1
    train_config.checkpoint_root_directory = None
    train_config.checkpointing_options = ocp.CheckpointManagerOptions(max_to_keep=1, create=True)
    mock_trainer.config = train_config

    result = train_distill.MaxTextDistillationTrainer.setup_checkpoint_manager_and_restore(
        mock_trainer, mock_iter, config
    )

    # Verify manager was swapped
    self.assertIsInstance(mock_trainer.checkpoint_manager, distillation_utils.MaxTextCheckpointManager)
    self.assertEqual(result, mock_iter)

  def test_setup_pipeline_restored(self):
    """Verifies that a checkpoint accurately restores the input pipeline iterator."""
    mock_trainer = mock.Mock()
    mock_manager = mock.Mock()
    restored_iter = mock.Mock()
    mock_manager.restore_iterator.return_value = restored_iter

    # Use real options
    train_config = mock.Mock()
    train_config.get_with_default.return_value = 1
    train_config.checkpoint_root_directory = None
    train_config.checkpointing_options = ocp.CheckpointManagerOptions(max_to_keep=1, create=True)
    mock_trainer.config = train_config  # set internally

    # We need to mock the constructor of MaxTextCheckpointManager to return our mock
    with mock.patch(
        "maxtext.trainers.post_train.distillation.distillation_utils.MaxTextCheckpointManager", return_value=mock_manager
    ):

      mock_trainer.model = mock.Mock()
      mock_trainer.optimizer = mock.Mock()
      mock_trainer._lora_enabled = False
      mock_trainer.config = train_config  # Set internal Tunix config

      mock_iter = mock.Mock()
      mock_iter.save = mock.Mock()
      config = mock.Mock()
      config.dataset_type = "grain"
      config.checkpoint_dir = self.test_dir

      mock_manager.maybe_restore.return_value = (10, {})

      result = train_distill.MaxTextDistillationTrainer.setup_checkpoint_manager_and_restore(
          mock_trainer, mock_iter, config
      )

      # Verify it returned the restored iterator, NOT the raw one
      self.assertEqual(result, restored_iter)

  def test_eval_step_calls_student_forward(self):
    """Verifies eval step correctly calls the student forward function and computes loss."""
    # 1. Initialize Trainer (bypass init)
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    # 2. Setup Input Mocks
    raw_inputs = mock.Mock()
    mock_batch = {
        "input_tokens": mock.Mock(),
        "positions": mock.Mock(),
        "attention_mask": mock.Mock(),
        "decoder_segment_ids": mock.Mock(),
        "targets": mock.Mock(),
        "targets_segmentation": None,
    }
    trainer.gen_model_input_fn = mock.Mock(return_value=mock_batch)

    # 3. Setup Model Mocks
    model_bundle = mock.Mock()
    student_model = mock.Mock()
    model_bundle.student_model = student_model

    # Setup return values for the strategy functions to track the data flow
    mock_student_output = mock.Mock()
    trainer.strategy.student_forward_fn.return_value = mock_student_output

    mock_labels = mock.Mock()
    trainer.strategy.create_labels.return_value = mock_labels

    mock_loss = mock.Mock()
    trainer.strategy.compute_eval_loss.return_value = mock_loss

    # 4. Execute the evaluation step
    actual_loss = trainer._eval_step(model_bundle, raw_inputs)

    # 5. --- ASSERTIONS ---

    # Verify input generation was called with the raw inputs
    trainer.gen_model_input_fn.assert_called_once_with(raw_inputs)

    # Verify student forward was called exactly once with the right kwargs
    trainer.strategy.student_forward_fn.assert_called_once_with(
        model=student_model,
        input_tokens=mock_batch["input_tokens"],
        positions=mock_batch["positions"],
        attention_mask=mock_batch["attention_mask"],
        decoder_segment_ids=mock_batch["decoder_segment_ids"],
        cache=None,
    )

    # Verify that the teacher forward function was NEVER called
    # (Assuming teacher_forward_fn exists on the strategy)
    if hasattr(trainer.strategy, "teacher_forward_fn"):
      trainer.strategy.teacher_forward_fn.assert_not_called()

    # Verify loss computation pipeline
    trainer.strategy.create_labels.assert_called_once_with(mock_batch["targets"], targets_segmentation=None)
    trainer.strategy.compute_eval_loss.assert_called_once_with(mock_student_output, mock_labels)

    # Verify it returns the correct loss
    self.assertEqual(actual_loss, mock_loss)

  def test_setup_pipeline_disabled(self):
    """Covers setup_checkpoint_manager_and_restore when checkpointing is disabled."""
    mock_trainer = mock.Mock()
    mock_trainer.model = mock.Mock()
    mock_trainer.optimizer = mock.Mock()
    mock_trainer._lora_enabled = False

    mock_iter = iter(range(20))  # No save method

    config = mock.Mock()
    config.dataset_type = "synthetic"  # Not grain
    config.checkpoint_dir = self.test_dir
    config.distill_save_trainable_params_only = False

    # Use real options
    train_config = mock.Mock()
    train_config.get_with_default.return_value = 1
    train_config.checkpoint_root_directory = None
    train_config.checkpointing_options = ocp.CheckpointManagerOptions(max_to_keep=1, create=True)
    mock_trainer.config = train_config

    with (
        mock.patch(
            "maxtext.trainers.post_train.distillation.distillation_utils.MaxTextCheckpointManager.maybe_restore"
        ) as mock_restore,
        mock.patch.object(train_distill, "_set_optimizer_step_counters") as mock_set_counters,
    ):
      mock_restore.return_value = (10, {})

      result = train_distill.MaxTextDistillationTrainer.setup_checkpoint_manager_and_restore(
          mock_trainer, mock_iter, config
      )

    # Should still swap manager (to MaxTextCheckpointManager) but with None iterator
    self.assertIsInstance(mock_trainer.checkpoint_manager, distillation_utils.MaxTextCheckpointManager)
    # Result should be original iterator, advanced past the 10 batches consumed before the checkpoint.
    self.assertIs(result, mock_iter)
    self.assertEqual(next(result), 10)
    # The (mocked) restore did not restore an optimizer state, so the step counters are set.
    mock_set_counters.assert_called_once_with(mock_trainer.optimizer, 10, grad_accum_steps=1)

  def test_resume_with_restored_optimizer_keeps_counters(self):
    """When the optimizer state is restored, its step counters are left untouched."""
    mock_trainer = mock.Mock()
    mock_manager = mock.Mock()
    mock_manager.maybe_restore.return_value = (3, {})
    mock_manager.restored_optimizer_state = True
    train_config = mock.Mock()
    train_config.get_with_default.return_value = 2
    mock_trainer.config = train_config
    config = mock.Mock()
    config.dataset_type = "synthetic"
    config.distill_share_frozen_teacher_weights = False
    raw_iter = iter(range(10))
    with (
        mock.patch.object(distillation_utils, "MaxTextCheckpointManager", return_value=mock_manager),
        mock.patch.object(train_distill, "_set_optimizer_step_counters") as mock_set_counters,
    ):
      result = train_distill.MaxTextDistillationTrainer.setup_checkpoint_manager_and_restore(
          mock_trainer, raw_iter, config
      )
    mock_set_counters.assert_not_called()
    # 3 steps x 2 gradient accumulation micro-batches were skipped.
    self.assertEqual(next(result), 6)

  def test_setup_checkpoint_manager_forwards_filter_and_skips_reshare_when_trainable_only(self):
    """Forwards wrt_filter and skips detach/re-share of frozen params only when trainable-only is active."""
    for trainable_only in (True, False):
      with self.subTest(trainable_only=trainable_only):
        # pylint: disable=no-value-for-parameter
        trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
        trainer.checkpoint_manager = None
        trainer.wrt_filter = mock.Mock(name="wrt_filter")
        trainer._student_freeze_param_filter = mock.Mock(name="freeze_filter")
        trainer.config = mock.Mock(checkpointing_options=None)
        trainer.config.get_with_default.return_value = 1
        trainer.model = mock.Mock(student_model=mock.Mock(), teacher_model=mock.Mock())
        trainer.optimizer = mock.Mock()
        cfg = mock.Mock(
            dataset_type="synthetic",
            enable_checkpointing=True,
            checkpoint_dir=self.test_dir,
            distill_share_frozen_teacher_weights=True,
            distill_save_trainable_params_only=trainable_only,
        )
        mock_manager = mock.Mock()
        mock_manager.latest_step.return_value = 5
        mock_manager.maybe_restore.return_value = (5, {})
        mock_manager.restored_optimizer_state = True
        with (
            mock.patch.object(distillation_utils, "MaxTextCheckpointManager", return_value=mock_manager) as mock_mgr_cls,
            mock.patch.object(train_distill.lti_utils, "detach_shared_params") as mock_detach,
            mock.patch.object(train_distill.lti_utils, "share_frozen_params") as mock_share,
        ):
          trainer.setup_checkpoint_manager_and_restore(iter(range(10)), cfg)
        self.assertIs(mock_mgr_cls.call_args.kwargs["trainable_param_filter"], trainer.wrt_filter)
        if trainable_only:
          mock_detach.assert_not_called()
          mock_share.assert_not_called()
        else:
          mock_detach.assert_called_once_with(trainer.model.student_model, trainer.model.teacher_model)
          mock_share.assert_called_once_with(
              trainer.model.student_model, trainer.model.teacher_model, trainer._student_freeze_param_filter
          )

  def test_set_optimizer_step_counters(self):
    """Advances schedule/accumulation counters while keeping Adam bias-correction and spike counters at 0."""
    schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=1e-2, warmup_steps=5, decay_steps=20, end_value=1e-4
    )
    expected_lr = float(schedule(7))

    with self.subTest(name="single_step_with_schedule_and_spike_dict"):
      model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
      tx = optax.inject_hyperparams(optax.adam)(learning_rate=schedule)
      optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
      # Wrap an extra dict matching skip_step_on_spikes's {"count": 0} state to ensure it is left at 0.
      spike_count = nnx.optimizer.OptArray(jnp.array(0, dtype=jnp.int32))
      optimizer.opt_state = ({"count": spike_count}, optimizer.opt_state)
      train_distill._set_optimizer_step_counters(optimizer, 7, grad_accum_steps=1)
      inject_state = optimizer.opt_state[1]
      adam_state = inject_state.inner_state[0]
      self.assertEqual(int(optimizer.step.get_value()), 7)
      self.assertEqual(int(inject_state.count.get_value()), 7)
      self.assertEqual(int(inject_state.hyperparams_states["learning_rate"].count.get_value()), 7)
      self.assertEqual(int(adam_state.count.get_value()), 0)
      self.assertEqual(int(spike_count.get_value()), 0)
      # Unwrap spike_count dict before running optimizer.update to verify resumed LR schedule.
      optimizer.opt_state = inject_state
      grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
      optimizer.update(model, grads)
      self.assertAlmostEqual(float(optimizer.opt_state.hyperparams["learning_rate"].get_value()), expected_lr, places=7)
      self.assertEqual(int(optimizer.opt_state.inner_state[0].count.get_value()), 1)

    with self.subTest(name="multisteps_grad_accum_window"):
      model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
      tx = optax.MultiSteps(optax.inject_hyperparams(optax.adam)(learning_rate=schedule), every_k_schedule=4)
      optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
      grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
      # Put MultiSteps in the middle of an accumulation window before setting counters.
      optimizer.update(model, grads)
      train_distill._set_optimizer_step_counters(optimizer, 7, grad_accum_steps=4)
      ms_state = optimizer.opt_state
      inject_state = ms_state.inner_opt_state
      adam_state = inject_state.inner_state[0]
      self.assertEqual(int(optimizer.step.get_value()), 28)
      self.assertEqual(int(ms_state.gradient_step.get_value()), 7)
      self.assertEqual(int(ms_state.mini_step.get_value()), 0)
      self.assertEqual(int(inject_state.count.get_value()), 7)
      self.assertEqual(int(inject_state.hyperparams_states["learning_rate"].count.get_value()), 7)
      self.assertEqual(int(adam_state.count.get_value()), 0)
      # First 3 micro-steps accumulate without updating weights; the 4th emits at schedule(7).
      init_kernel = np.array(model.kernel.get_value())
      for _ in range(3):
        optimizer.update(model, grads)
        np.testing.assert_array_equal(np.array(model.kernel.get_value()), init_kernel)
      optimizer.update(model, grads)
      self.assertFalse(np.array_equal(np.array(model.kernel.get_value()), init_kernel))
      self.assertAlmostEqual(
          float(optimizer.opt_state.inner_opt_state.hyperparams["learning_rate"].get_value()), expected_lr, places=7
      )
      self.assertEqual(int(optimizer.opt_state.gradient_step.get_value()), 8)
      self.assertEqual(int(optimizer.opt_state.inner_opt_state.inner_state[0].count.get_value()), 1)

  def test_post_process_train_step(self):
    """Verifies metrics are moved from aux dict to the trainer buffer."""
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.wrt_filter = lambda path, x: True  # type: ignore
    trainer.kl_soft_stop = None

    # Setup MetricsBuffer mock
    mock_buffer = mock.Mock()
    mock_buffer.additional_metrics = {}
    trainer._buffered_train_metrics = mock_buffer

    # Simulate auxiliary output from strategy — now (sum, count) pairs.
    aux_metrics = {
        "distill/kl_div_at_T": (jnp.array(0.5), jnp.array(1.0)),
        "distill/soft_loss": (jnp.array(1.2), jnp.array(2.0)),
    }

    # Run Hook
    trainer._post_process_train_step(aux_metrics)

    # Verify buffer updated
    self.assertIn("distill/kl_div_at_T", mock_buffer.additional_metrics)
    self.assertIn("distill/soft_loss", mock_buffer.additional_metrics)

    # Verify value appended to list — stored as the (sum, count) tuple.
    values_list = mock_buffer.additional_metrics["distill/kl_div_at_T"][0]
    s, c = values_list[0]
    self.assertEqual(float(s), 0.5)
    self.assertEqual(float(c), 1.0)

  def test_gradient_accumulation_requires_k_passes_for_update(self):
    """Verifies that weights only update after k distinct forward passes."""

    # 1. Setup a minimal NNX model
    class DummyModel(nnx.Module):

      def __init__(self):
        self.linear = nnx.Linear(in_features=2, out_features=2, rngs=nnx.Rngs(0))

      def __call__(self, x):
        return self.linear(x)

    student = DummyModel()
    teacher = DummyModel()
    model_bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)

    # Snapshot the initial weights
    initial_weights = student.linear.kernel.get_value().copy()

    # 2. Setup Optimizer with MultiSteps (Accumulate over 2 passes)
    base_optimizer = optax.sgd(learning_rate=0.1)
    accumulating_optimizer = optax.MultiSteps(base_optimizer, every_k_schedule=2)
    nnx_opt = nnx.Optimizer(student, accumulating_optimizer, wrt=nnx.Param)

    # 3. Initialize Trainer and Mocks
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.strategy = mock.Mock()
    trainer.wrt_filter = lambda path, x: True  # type: ignore

    dummy_batch = {
        "input_tokens": jnp.ones((1, 2)),
        "positions": None,
        "targets": None,
        "teacher_output": jnp.array([1.0, 1.0]),
    }
    trainer.gen_model_input_fn = mock.Mock(return_value=dummy_batch)
    trainer.strategy.create_labels.return_value = None

    # 4. Mock the forward pass to COUNT how many times it executes
    # We wrap the actual dummy model execution in a mock to track it.
    mock_student_forward = mock.Mock(side_effect=lambda model, **kwargs: model(dummy_batch["input_tokens"]))
    trainer.strategy.student_forward_fn = mock_student_forward

    trainer.strategy.compute_loss.side_effect = lambda s_out, t_out, labels, step=None: (jnp.sum(s_out), {"aux": 1.0})

    # --- EXECUTE PASS 1 ---
    trainer._train_step(model_bundle, nnx_opt, None, dummy_batch)

    # ASSERTIONS AFTER PASS 1:
    # Verify exactly ONE forward pass happened
    self.assertEqual(mock_student_forward.call_count, 1)

    # Verify weights are completely UNCHANGED
    np.testing.assert_allclose(
        student.linear.kernel.get_value(), initial_weights, err_msg="Weights should not update on the first pass."
    )

    # --- EXECUTE PASS 2 ---
    trainer._train_step(model_bundle, nnx_opt, None, dummy_batch)

    # ASSERTIONS AFTER PASS 2:
    # Verify exactly TWO forward passes have now happened
    self.assertEqual(mock_student_forward.call_count, 2)

    # Verify weights HAVE changed
    with self.assertRaises(AssertionError, msg="Weights should have updated on the second pass."):
      np.testing.assert_allclose(student.linear.kernel.get_value(), initial_weights)

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.tokenizer.build_tokenizer")
  def test_train_save_and_resume(self, mock_build_tokenizer):
    """Verifies that the trainer can save a checkpoint and resume from it."""
    # Provide a dummy tokenizer
    mock_tok = mock.Mock()
    mock_tok.pad_id = 0
    mock_build_tokenizer.return_value = mock_tok

    base_config_path = get_test_config_path()
    base_args = [
        "",
        base_config_path,
        f"base_output_directory={self.test_dir}",
        "run_name=distill_resume_test",
        'metrics_dir=""',
        "dataset_type=synthetic",
        "vocab_size=32",
        "base_emb_dim=8",
        "base_num_query_heads=1",
        "base_num_kv_heads=1",
        "base_mlp_dim=16",
        "base_num_decoder_layers=1",
        "head_dim=8",
        "per_device_batch_size=1",
        "max_target_length=16",
        "enable_checkpointing=True",
        "async_checkpointing=False",
        "checkpoint_period=1",
        "save_checkpoint_on_completion=True",
        "log_period=1",
        "eval_interval=0",
        "use_sft=False",
        "distill_beta=0.0",
        "dataset_path=/",  # Not used for synthetic, but required by some checks
        "enable_checkpointing=True",
    ]

    # Run 1: Train for 1 step
    argv_run1 = base_args + ["steps=1"]
    global_config_1 = pyconfig.initialize(argv_run1)
    student_config_1 = pyconfig.initialize(argv_run1, **global_config_1.student_overrides)
    teacher_config_1 = pyconfig.initialize(argv_run1, **global_config_1.teacher_overrides)

    # Execute first run
    train_distill.train_distill(student_config_1, teacher_config_1)

    # Run 2: Resume and train up to step 2
    argv_run2 = base_args + ["steps=2"]
    global_config_2 = pyconfig.initialize(argv_run2)
    student_config_2 = pyconfig.initialize(argv_run2, **global_config_2.student_overrides)
    teacher_config_2 = pyconfig.initialize(argv_run2, **global_config_2.teacher_overrides)

    # Wrap the checkpoint manager creation to spy on maybe_restore
    original_maybe_restore = distillation_utils.MaxTextCheckpointManager.maybe_restore
    with mock.patch.object(distillation_utils.MaxTextCheckpointManager, "maybe_restore", autospec=True) as mock_restore:
      # Actually call the original to preserve behavior
      def side_effect(self, *args, **kwargs):
        return original_maybe_restore(self, *args, **kwargs)

      mock_restore.side_effect = side_effect

      # Execute second run
      train_distill.train_distill(student_config_2, teacher_config_2)

      # Verify that restore was called and returned train_steps = 1
      self.assertTrue(mock_restore.called)
      # Check the actual return value of the mocked call would be (1, ...) but it's hard to assert directly
      # On the spy's return we know it was called. To be safe, we can check the checkpoint directory.

    # Check that step 2 checkpoint was written
    # The checkpoints should be stored in {test_dir}/distill_resume_test/checkpoints
    checkpoint_dir = os.path.join(self.test_dir, "distill_resume_test", "checkpoints")
    self.assertTrue(os.path.exists(checkpoint_dir), f"Checkpoint directory {checkpoint_dir} not found")

    # List contents of checkpoint dir
    checkpoints = os.listdir(checkpoint_dir)
    # Checkpoints are usually named '0/', '1/', etc.
    # With steps=1 and steps=2 and checkpoint_period=1, we should have '1' and '2' (or similar).
    self.assertTrue(any(c == "1" or c.endswith("1") for c in checkpoints), f"Checkpoint 1 not found in {checkpoints}")
    self.assertTrue(any(c == "2" or c.endswith("2") for c in checkpoints), f"Checkpoint 2 not found in {checkpoints}")

  @mock.patch.object(distillation_utils, "calculate_distillation_tflops_per_device", return_value=(0.0, 0.0, 0.0))
  def test_checkpointing_and_resume(self, _mock_tflops):
    """Trains a few steps, saves a checkpoint, and resumes from it."""

    # 1. Setup minimal dummy model and models bundle
    class DummyModel(nnx.Module):

      def __init__(self):
        self.linear = nnx.Linear(in_features=2, out_features=2, rngs=nnx.Rngs(0))

      def __call__(self, input_tokens, **kwargs):
        # We need an output compatible with the dummy strategy
        return self.linear(jnp.ones((1, 2)))

    student1 = DummyModel()
    teacher1 = DummyModel()
    bundle1 = train_distill.ModelBundle(teacher_model=teacher1, student_model=student1)

    # 2. Setup strategy and trainer config
    strategy = mock.Mock()
    strategy.compute_loss.side_effect = lambda s_out, t_out, labels, step=None: (jnp.sum(s_out.logits), {"aux": 1.0})
    strategy.labels_fn.return_value = None
    strategy.student_forward_fn = lambda model, **kw: distillation_utils.DistillationForwardOutput(
        logits=model(kw["input_tokens"])
    )
    strategy.teacher_forward_fn = lambda model, **kw: distillation_utils.DistillationForwardOutput(
        logits=model(kw["input_tokens"])
    )

    config = mock.Mock()
    config.checkpoint_dir = self.test_dir
    config.dataset_type = "synthetic"
    config.lora_enabled = False
    config.distill_save_trainable_params_only = False
    config.distill_skip_optimizer_checkpoint = False

    # pylint: disable=import-outside-toplevel
    from tunix.sft import peft_trainer

    train_config = peft_trainer.TrainingConfig(
        max_steps=2,
        eval_every_n_steps=0,
        checkpointing_options=ocp.CheckpointManagerOptions(save_interval_steps=1, max_to_keep=2, create=True),
        gradient_accumulation_steps=1,
    )

    optimizer1 = optax.sgd(0.1)

    trainer1 = train_distill.MaxTextDistillationTrainer(
        model=bundle1,
        strategy=strategy,
        optimizer=optimizer1,
        training_config=train_config,
        student_config=mock.Mock(distill_kl_early_stop_enable=False),
        teacher_config=mock.Mock(),
    )
    trainer1._lora_enabled = False
    trainer1.is_managed_externally = True

    # Mock input mapping
    def mock_gen_model_input_fn(batch):
      if isinstance(batch, dict):
        return batch

      def _get(obj, attr, default=None):
        if isinstance(obj, dict):
          return obj.get(attr, default)
        return getattr(obj, attr, default)

      return {
          "input_tokens": _get(batch, "input_tokens"),
          "positions": _get(batch, "positions"),
          "attention_mask": _get(batch, "input_mask"),
          "decoder_segment_ids": _get(batch, "decoder_segment_ids"),
          "targets": _get(batch, "targets"),
          "targets_position": _get(batch, "targets_position"),
          "targets_segmentation": _get(batch, "targets_segmentation"),
          "cache": None,
      }

    trainer1 = trainer1.with_gen_model_input_fn(mock_gen_model_input_fn)

    # 3. Restore pipeline (creates the MaxTextCheckpointManager)
    # pylint: disable=unexpected-keyword-arg
    dummy_input = distillation_utils.MaxTextTrainingInput(
        input_tokens=jnp.ones((1, 2)),
        input_mask=jnp.ones((1, 2), dtype=bool),
    )
    dummy_iter = iter([dummy_input, dummy_input])

    trainer1.setup_checkpoint_manager_and_restore(dummy_iter, config)

    # Train for 2 steps
    trainer1.train(dummy_iter, None)

    trainer1.checkpoint_manager.wait_until_finished()

    # Verify checkpoint exists
    self.assertEqual(trainer1.checkpoint_manager.latest_step(), 2)
    saved_weights = student1.linear.kernel.get_value().copy()

    # 4. Resume
    student2 = DummyModel()
    teacher2 = DummyModel()
    bundle2 = train_distill.ModelBundle(teacher_model=teacher2, student_model=student2)
    optimizer2 = optax.sgd(0.1)

    trainer2 = train_distill.MaxTextDistillationTrainer(
        model=bundle2,
        strategy=strategy,
        optimizer=optimizer2,
        training_config=train_config,
        student_config=mock.Mock(distill_kl_early_stop_enable=False),
        teacher_config=mock.Mock(),
    )
    trainer2._lora_enabled = False

    # Call setup_checkpoint_manager_and_restore to resume
    trainer2.setup_checkpoint_manager_and_restore(iter([]), config)

    # We expect _train_steps to be restored to 2
    self.assertEqual(trainer2._train_steps, 2)

    # Verify weights are identical to the trained ones, rather than the fresh ones
    np.testing.assert_allclose(student2.linear.kernel.get_value(), saved_weights)

    if hasattr(trainer1.checkpoint_manager, "wait_until_finished"):
      trainer1.checkpoint_manager.wait_until_finished()
    if hasattr(trainer2.checkpoint_manager, "wait_until_finished"):
      trainer2.checkpoint_manager.wait_until_finished()

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.MaxTextDistillationTrainer")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.input_pipeline_interface.create_data_iterator")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.get_maxtext_model")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.tokenizer.build_tokenizer")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.maxtext_utils.create_device_mesh")
  @mock.patch("maxtext.configs.pyconfig.initialize")
  def test_main_offline_mode_skips_teacher_loading(
      self,
      mock_pyconfig_init,
      mock_create_mesh,
      mock_build_tokenizer,
      mock_get_model,
      mock_create_iterator,
      mock_trainer_cls,
  ):
    """Verifies offline mode (offline_data_dir is set) skips teacher model loading."""
    # 1. Configs
    devices = jax.devices()[:1]
    mock_create_mesh.return_value = np.array(devices)
    mock_global = mock.Mock()
    mock_global.student_overrides = {}
    mock_global.teacher_overrides = {}  # No checkpoint needed
    mock_global.offline_data_dir = "gs://bucket/data"  # Triggers offline mode
    mock_global.base_output_directory = ""
    mock_global.run_name = ""
    mock_global.distill_fused_lm_head = False

    mock_student_cfg = mock.Mock()
    mock_student_cfg.vocab_size = 32000
    mock_student_cfg.mesh_axes = ("data",)
    mock_student_cfg.dataset_type = "grain"
    mock_student_cfg.data_sharding = DEFAULT_DATA_SHARDING

    # Add dummy numbers for optimizer math
    mock_student_cfg.learning_rate = 1e-4
    mock_student_cfg.warmup_steps_fraction = 0.1
    mock_student_cfg.learning_rate_final_fraction = 0.1
    mock_student_cfg.steps = 100
    mock_student_cfg.checkpoint_period = 10
    mock_student_cfg.gradient_clipping_threshold = 0.0
    mock_student_cfg.eval_interval = -1
    mock_student_cfg.gradient_accumulation_steps = 1
    mock_student_cfg.global_batch_size = 8
    mock_student_cfg.data_sharding = ("fsdp",)

    # Add dummy numbers for strategy math/logic
    mock_student_cfg.distill_temperature = 1.0
    mock_student_cfg.distill_alpha = 0.5
    mock_student_cfg.distill_beta = 0.0
    mock_student_cfg.distill_layer_indices = None
    mock_student_cfg.distill_feature_loss_type = "cosine"
    mock_student_cfg.distill_fused_lm_head = False
    mock_student_cfg.use_sft = False
    mock_student_cfg.enable_dropout = False

    # LTI related attributes
    mock_student_cfg.learn_to_init_mode = False
    mock_student_cfg.distill_weights_copy_map = {}
    mock_student_cfg.distill_student_weights_share_map = {}
    mock_student_cfg.get_keys.return_value = {}
    mock_student_cfg.student_params_to_update = []

    # Add scheduling attributes
    mock_student_cfg.distill_alpha_end = None
    mock_student_cfg.distill_alpha_schedule = "constant"
    mock_student_cfg.distill_temperature_end = None
    mock_student_cfg.distill_temperature_schedule = "constant"
    mock_student_cfg.distill_beta_end = None
    mock_student_cfg.distill_beta_schedule = "constant"
    mock_student_cfg.distill_reverse_kl_weight = 0.0
    mock_student_cfg.distill_grpo_clip_eps = 0.2
    mock_student_cfg.distill_grpo_kl_weight = 0.25
    mock_student_cfg.distill_grpo_pos_only_kl = True
    mock_student_cfg.distill_grpo_seq_norm = True
    mock_student_cfg.distill_grpo_neg_tail_tokens = 128
    mock_student_cfg.distill_grpo_stop_token_ids = [1, 106]
    mock_student_cfg.distill_offline_grpo_advantages_path = ""

    # Add dummy variables for Checkpointer and Logger
    mock_student_cfg.max_num_checkpoints_to_keep = 1
    mock_student_cfg.async_checkpointing = False
    mock_student_cfg.profiler = "none"
    mock_student_cfg.tensorboard_dir = ""
    mock_student_cfg.checkpoint_dir = ""
    mock_student_cfg.log_period = 10
    mock_student_cfg.save_checkpoint_on_completion = False
    mock_student_cfg.logical_axis_rules = []

    # main() validates that student/teacher share batch shape — set explicit
    # equal scalars on both mocks so the assertion passes.
    mock_student_cfg.per_device_batch_size = 1
    mock_student_cfg.max_target_length = 16
    mock_student_cfg.gradient_accumulation_steps = 1
    mock_student_cfg.enable_goodput_recording = False
    mock_student_cfg.monitor_goodput = False
    mock_student_cfg.optimizer_device_resident_gib = 0.0

    mock_teacher_cfg = mock.Mock()
    mock_teacher_cfg.vocab_size = 32000
    mock_teacher_cfg.per_device_batch_size = 1
    mock_teacher_cfg.max_target_length = 16
    mock_teacher_cfg.gradient_accumulation_steps = 1
    mock_teacher_cfg.distill_fused_lm_head = False
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    # 2. Model Loading
    mock_student_model = mock.Mock()
    mock_get_model.return_value = mock_student_model

    # 3. Tokenizer & Data Iterator
    mock_build_tokenizer.return_value = mock.Mock(pad_id=0)
    mock_create_iterator.return_value = (None, None)

    train_distill.main(["train_distill.py", "config.yml"])

    # 4. Assertions
    # checking to ensure get_maxtext_model is only called once for student and not for teacher
    mock_get_model.assert_called_once_with(mock_student_cfg, mock.ANY)

    trainer_init_kwargs = mock_trainer_cls.call_args.kwargs
    model_bundle = trainer_init_kwargs["model"]
    # check that student model is set but teacher model is None since offline mode should skip loading teacher
    self.assertIs(model_bundle.student_model, mock_student_model)
    self.assertIsNone(model_bundle.teacher_model)

  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.MaxTextDistillationTrainer")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.input_pipeline_interface.create_data_iterator")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.get_maxtext_model")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.tokenizer.build_tokenizer")
  @mock.patch("maxtext.trainers.post_train.distillation.train_distill.maxtext_utils.create_device_mesh")
  @mock.patch("maxtext.configs.pyconfig.initialize")
  def test_main_online_mode_loads_teacher(
      self,
      mock_pyconfig_init,
      mock_create_mesh,
      mock_build_tokenizer,
      mock_get_model,
      mock_create_iterator,
      mock_trainer_cls,
  ):
    """Verifies online mode (offline_data_dir is None) loads both student and teacher models."""
    devices = jax.devices()[:1]
    mock_create_mesh.return_value = np.array(devices)
    mock_global = mock.Mock()
    mock_global.student_overrides = {}
    mock_global.teacher_overrides = {"load_parameters_path": "gs://ckpt"}
    mock_global.offline_data_dir = None  # Triggers online mode
    mock_global.base_output_directory = ""
    mock_global.run_name = ""
    mock_global.distill_fused_lm_head = False

    mock_student_cfg = mock.Mock()
    mock_student_cfg.vocab_size = 32000
    mock_student_cfg.mesh_axes = ("data",)
    mock_student_cfg.dataset_type = "grain"
    mock_student_cfg.data_sharding = DEFAULT_DATA_SHARDING

    # Add dummy numbers for optimizer math
    mock_student_cfg.learning_rate = 1e-4
    mock_student_cfg.warmup_steps_fraction = 0.1
    mock_student_cfg.learning_rate_final_fraction = 0.1
    mock_student_cfg.steps = 100
    mock_student_cfg.checkpoint_period = 10
    mock_student_cfg.gradient_clipping_threshold = 0.0
    mock_student_cfg.eval_interval = -1
    mock_student_cfg.gradient_accumulation_steps = 1
    mock_student_cfg.global_batch_size = 8
    mock_student_cfg.data_sharding = ("fsdp",)

    # Add dummy numbers for strategy math/logic
    mock_student_cfg.distill_temperature = 1.0
    mock_student_cfg.distill_alpha = 0.5
    mock_student_cfg.distill_beta = 0.0
    mock_student_cfg.distill_layer_indices = None
    mock_student_cfg.distill_feature_loss_type = "cosine"
    mock_student_cfg.distill_fused_lm_head = False
    mock_student_cfg.use_sft = False
    mock_student_cfg.enable_dropout = False

    # LTI-attributes
    mock_student_cfg.learn_to_init_mode = False
    mock_student_cfg.distill_weights_copy_map = {}
    mock_student_cfg.distill_student_weights_share_map = {}
    mock_student_cfg.get_keys.return_value = {}
    mock_student_cfg.student_params_to_update = []

    # Add scheduling attributes
    mock_student_cfg.distill_alpha_end = None
    mock_student_cfg.distill_alpha_schedule = "constant"
    mock_student_cfg.distill_temperature_end = None
    mock_student_cfg.distill_temperature_schedule = "constant"
    mock_student_cfg.distill_beta_end = None
    mock_student_cfg.distill_beta_schedule = "constant"
    mock_student_cfg.distill_reverse_kl_weight = 0.0
    mock_student_cfg.distill_grpo_clip_eps = 0.2
    mock_student_cfg.distill_grpo_kl_weight = 0.25
    mock_student_cfg.distill_grpo_pos_only_kl = True
    mock_student_cfg.distill_grpo_seq_norm = True
    mock_student_cfg.distill_grpo_neg_tail_tokens = 128
    mock_student_cfg.distill_grpo_stop_token_ids = [1, 106]
    mock_student_cfg.distill_offline_grpo_advantages_path = ""

    # Add dummy variables for Checkpointer and Logger
    mock_student_cfg.max_num_checkpoints_to_keep = 1
    mock_student_cfg.async_checkpointing = False
    mock_student_cfg.profiler = "none"
    mock_student_cfg.tensorboard_dir = ""
    mock_student_cfg.checkpoint_dir = ""
    mock_student_cfg.log_period = 10
    mock_student_cfg.save_checkpoint_on_completion = False
    mock_student_cfg.logical_axis_rules = []

    # main() validates that student/teacher share batch shape — set explicit
    # equal scalars on both mocks so the assertion passes.
    mock_student_cfg.per_device_batch_size = 1
    mock_student_cfg.max_target_length = 16
    mock_student_cfg.gradient_accumulation_steps = 1
    mock_student_cfg.enable_goodput_recording = False
    mock_student_cfg.monitor_goodput = False
    mock_student_cfg.optimizer_device_resident_gib = 0.0

    mock_teacher_cfg = mock.Mock()
    mock_teacher_cfg.vocab_size = 32000
    mock_teacher_cfg.per_device_batch_size = 1
    mock_teacher_cfg.max_target_length = 16
    mock_teacher_cfg.gradient_accumulation_steps = 1
    mock_teacher_cfg.distill_fused_lm_head = False
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    mock_student_model = mock.Mock()
    mock_teacher_model = mock.Mock()
    # The teacher is loaded before the student in online mode
    mock_get_model.side_effect = [mock_teacher_model, mock_student_model]

    mock_build_tokenizer.return_value = mock.Mock(pad_id=0)
    mock_create_iterator.return_value = (mock.Mock(), mock.Mock())

    train_distill.main(["train_distill.py", "config.yml"])

    # checking to ensure get_maxtext_model is called for both student and teacher since online mode should load both
    self.assertEqual(mock_get_model.call_count, 2)
    mock_get_model.assert_any_call(mock_student_cfg, mock.ANY)
    mock_get_model.assert_any_call(mock_teacher_cfg, mock.ANY)

    trainer_init_kwargs = mock_trainer_cls.call_args.kwargs
    model_bundle = trainer_init_kwargs["model"]
    # check that both student and teacher models are set since online mode should load both
    self.assertIs(model_bundle.student_model, mock_student_model)
    self.assertIs(model_bundle.teacher_model, mock_teacher_model)

  def test_teacher_argv_forwards_only_batch_shape_flags(self):
    """Student-only CLI flags must not reach the teacher config; batch-shape flags must."""
    argv = [
        "train_distill.py",
        "config.yml",
        "per_device_batch_size=2",
        "max_target_length=64",
        "--max_prefill_predict_length=32",
        "gradient_accumulation_steps=4",
        "weight_sparsity_n=2",
        "weight_sparsity_m=4",
        "student_params_to_update=[decoder/layers_0/]",
        "num_query_heads=16",
        "load_parameters_path=gs://student",
    ]
    with self.subTest(name="with_yaml_and_mixed_flags"):
      self.assertEqual(
          train_distill._teacher_argv(argv),
          [
              "train_distill.py",
              "config.yml",
              "per_device_batch_size=2",
              "max_target_length=64",
              "--max_prefill_predict_length=32",
              "gradient_accumulation_steps=4",
          ],
      )
    with self.subTest(name="script_only"):
      self.assertEqual(train_distill._teacher_argv(["train_distill.py"]), ["train_distill.py"])
    with self.subTest(name="without_yaml"):
      self.assertEqual(
          train_distill._teacher_argv(["train_distill.py", "weight_sparsity_n=2", "max_target_length=64"]),
          ["train_distill.py", "max_target_length=64"],
      )
    with self.subTest(name="tunix_ga"):
      self.assertEqual(
          train_distill._teacher_argv(
              [
                  "train_distill.py",
                  "config.yml",
                  "per_device_batch_size=2",
                  "max_target_length=64",
                  "--max_prefill_predict_length=32",
                  "gradient_accumulation_steps=4",
                  "use_tunix_gradient_accumulation=True",
                  "weight_sparsity_n=2",
              ]
          ),
          [
              "train_distill.py",
              "config.yml",
              "per_device_batch_size=2",
              "max_target_length=64",
              "--max_prefill_predict_length=32",
              "gradient_accumulation_steps=4",
              "use_tunix_gradient_accumulation=True",
          ],
      )
    with self.subTest(name="empty"):
      self.assertEqual(train_distill._teacher_argv([]), [])

  def test_jit_train_and_eval_step_shards_optimizer_on_maxtext_mesh(self):
    """jit_train_and_eval_step shards the optimizer on maxtext_mesh before deferring to Tunix."""
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.maxtext_mesh = mock.Mock()
    trainer._jitted_train_step_fn = None
    trainer._shard_optimizer = mock.Mock()
    with mock.patch.object(
        train_distill.peft_trainer.PeftTrainer, "jit_train_and_eval_step", return_value="ok"
    ) as mock_super:
      result = trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=False)
    self.assertEqual(result, "ok")
    trainer._shard_optimizer.assert_called_once_with(trainer.maxtext_mesh)
    mock_super.assert_called_once_with(skip_jit=False, cache_nnx_graph=False)

  def test_jit_train_and_eval_step_skips_resharding_when_not_needed(self):
    """_shard_optimizer is skipped when skip_jit=True, already jitted, or maxtext_mesh is None."""
    cases = [
        ("skip_jit", True, None, mock.Mock()),
        ("already_jitted", False, mock.Mock(), mock.Mock()),
        ("no_mesh", False, None, None),
    ]
    for name, skip_jit, cached_fn, mesh in cases:
      with self.subTest(name=name):
        # pylint: disable=no-value-for-parameter
        trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
        trainer.maxtext_mesh = mesh
        trainer._jitted_train_step_fn = cached_fn
        trainer._shard_optimizer = mock.Mock()
        with mock.patch.object(
            train_distill.peft_trainer.PeftTrainer, "jit_train_and_eval_step", return_value="ok"
        ) as mock_super:
          result = trainer.jit_train_and_eval_step(skip_jit=skip_jit, cache_nnx_graph=False)
        self.assertEqual(result, "ok")
        trainer._shard_optimizer.assert_not_called()
        mock_super.assert_called_once_with(skip_jit=skip_jit, cache_nnx_graph=False)

  def test_setup_checkpoint_manager_root_directory_respects_enable_checkpointing(self):
    """root_directory is None when enable_checkpointing is False, and checkpoint_dir when True."""
    for enabled, expected_dir in [(False, None), (True, "/tmp/ckpts")]:
      with self.subTest(enable_checkpointing=enabled):
        # pylint: disable=no-value-for-parameter
        trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
        trainer.checkpoint_manager = None
        trainer.config = mock.Mock(checkpointing_options=None)
        trainer.config.get_with_default.return_value = 1
        trainer.model = mock.Mock()
        trainer.optimizer = mock.Mock()
        cfg = mock.Mock(enable_checkpointing=enabled, checkpoint_dir="/tmp/ckpts")
        with mock.patch.object(distillation_utils, "MaxTextCheckpointManager") as mock_mgr_cls:
          mock_mgr = mock_mgr_cls.return_value
          mock_mgr.maybe_restore.return_value = (0, {})
          trainer.setup_checkpoint_manager_and_restore(iter([]), cfg)
        self.assertEqual(mock_mgr_cls.call_args.kwargs["root_directory"], expected_dir)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_isolates_teacher_from_student_cli_flags(self, mock_pyconfig_init, _mock_pathways, mock_train):
    """main() builds the teacher config without student-only CLI flags."""
    mock_global = mock.Mock()
    mock_global.student_overrides = {"weight_sparsity_n": 2}
    mock_global.teacher_overrides = {"load_parameters_path": "gs://teacher"}
    mock_global.offline_data_dir = None
    mock_global.base_output_directory = ""
    mock_global.run_name = ""
    mock_global.distill_beta = 0.0
    mock_global.distill_layer_indices = None
    mock_global.distill_fused_lm_head = False
    batch_cfg = {
        "per_device_batch_size": 2,
        "max_target_length": 64,
        "gradient_accumulation_steps": 1,
        "distill_beta": 0.0,
        "distill_fused_lm_head": False,
    }
    mock_student_cfg = mock.Mock(**batch_cfg)
    mock_teacher_cfg = mock.Mock(**batch_cfg)
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    argv = [
        "train_distill.py",
        "config.yml",
        "per_device_batch_size=2",
        "max_target_length=64",
        "weight_sparsity_n=2",
        "student_params_to_update=[decoder/layers_0/]",
        "load_parameters_path=gs://student",
    ]
    train_distill.main(argv)

    student_call, teacher_call = mock_pyconfig_init.call_args_list[1:]
    self.assertEqual(student_call.args[0], argv)
    self.assertEqual(student_call.kwargs, {"weight_sparsity_n": 2})
    self.assertEqual(
        teacher_call.args[0], ["train_distill.py", "config.yml", "per_device_batch_size=2", "max_target_length=64"]
    )
    self.assertEqual(
        teacher_call.kwargs,
        {
            "load_parameters_path": "gs://teacher",
            "distill_beta": 0.0,
            "distill_fused_lm_head": False,
            "distill_share_frozen_teacher_weights": False,
            "distill_offload_unshared_teacher_params": False,
            "distill_save_trainable_params_only": False,
            "distill_skip_optimizer_checkpoint": False,
            "distill_checkpoint_steps": [],
            "distill_donate_model": False,
            "distill_skip_grad_norm": False,
            "distill_offline_grpo_advantages_path": "",
        },
    )
    mock_train.assert_called_once_with(mock_student_cfg, mock_teacher_cfg, False, None)

  @staticmethod
  def _make_fused_main_mocks(
      *,
      global_fused: bool,
      student_fused: bool,
      teacher_fused: bool,
      chunks: int = 8,
      student_overrides: dict[str, object] | None = None,
      teacher_overrides: dict[str, object] | None = None,
  ):
    """Builds mocked (global, student, teacher) configs for train_distill.main fused-LM-head tests."""
    mock_global = mock.Mock(
        student_overrides=student_overrides or {},
        teacher_overrides=teacher_overrides or {"load_parameters_path": "gs://teacher"},
        offline_data_dir=None,
        base_output_directory="",
        run_name="",
        distill_beta=0.0,
        distill_layer_indices=None,
        distill_fused_lm_head=global_fused,
        distill_lm_head_chunks=chunks,
    )
    batch_cfg = {
        "per_device_batch_size": 2,
        "max_target_length": 64,
        "gradient_accumulation_steps": 1,
        "distill_beta": 0.0,
    }
    mock_student_cfg = mock.Mock(**batch_cfg, distill_fused_lm_head=student_fused)
    mock_teacher_cfg = mock.Mock(**batch_cfg, distill_fused_lm_head=teacher_fused)
    return mock_global, mock_student_cfg, mock_teacher_cfg

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_forwards_fused_lm_head_to_teacher(self, mock_pyconfig_init, unused_mock_pathways, mock_train):
    """main() forwards distill_fused_lm_head and distill_lm_head_chunks to teacher_overrides."""
    mock_global, mock_student_cfg, mock_teacher_cfg = self._make_fused_main_mocks(
        global_fused=True, student_fused=True, teacher_fused=True, chunks=8
    )
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    train_distill.main(["train_distill.py", "config.yml", "distill_fused_lm_head=True", "distill_lm_head_chunks=8"])

    teacher_call = mock_pyconfig_init.call_args_list[2]
    self.assertEqual(
        teacher_call.kwargs,
        {
            "load_parameters_path": "gs://teacher",
            "distill_beta": 0.0,
            "distill_fused_lm_head": True,
            "distill_lm_head_chunks": 8,
            "distill_share_frozen_teacher_weights": False,
            "distill_offload_unshared_teacher_params": False,
            "distill_save_trainable_params_only": False,
            "distill_skip_optimizer_checkpoint": False,
            "distill_checkpoint_steps": [],
            "distill_donate_model": False,
            "distill_skip_grad_norm": False,
            "distill_offline_grpo_advantages_path": "",
        },
    )
    mock_train.assert_called_once_with(mock_student_cfg, mock_teacher_cfg, False, None)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_forwards_cli_false_fused_lm_head_override_to_teacher(
      self, mock_pyconfig_init, unused_mock_pathways, mock_train
  ):
    """CLI distill_fused_lm_head=False is forwarded to teacher_overrides so YAML True is overridden."""
    mock_global, mock_student_cfg, mock_teacher_cfg = self._make_fused_main_mocks(
        global_fused=False, student_fused=False, teacher_fused=False
    )
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    train_distill.main(["train_distill.py", "config.yml", "distill_fused_lm_head=False"])

    teacher_call = mock_pyconfig_init.call_args_list[2]
    self.assertEqual(
        teacher_call.kwargs,
        {
            "load_parameters_path": "gs://teacher",
            "distill_beta": 0.0,
            "distill_fused_lm_head": False,
            "distill_share_frozen_teacher_weights": False,
            "distill_offload_unshared_teacher_params": False,
            "distill_save_trainable_params_only": False,
            "distill_skip_optimizer_checkpoint": False,
            "distill_checkpoint_steps": [],
            "distill_donate_model": False,
            "distill_skip_grad_norm": False,
            "distill_offline_grpo_advantages_path": "",
        },
    )
    mock_train.assert_called_once_with(mock_student_cfg, mock_teacher_cfg, False, None)

  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_rejects_mismatched_fused_lm_head(self, mock_pyconfig_init, unused_mock_pathways):
    """main() rejects mismatched distill_fused_lm_head between student and teacher."""
    mock_global, mock_student_cfg, mock_teacher_cfg = self._make_fused_main_mocks(
        global_fused=False,
        student_fused=True,
        teacher_fused=False,
        student_overrides={"distill_fused_lm_head": True},
        teacher_overrides={"load_parameters_path": "gs://teacher", "distill_fused_lm_head": False},
    )
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    with self.assertRaisesRegex(ValueError, "distill_fused_lm_head must match"):
      train_distill.main(["train_distill.py", "config.yml"])

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_forwards_distill_layer_indices_to_teacher(self, mock_pyconfig_init, unused_mock_pathways, mock_train):
    """main() forwards global_config.distill_layer_indices to teacher_overrides when not overridden."""
    mock_global, mock_student_cfg, mock_teacher_cfg = self._make_fused_main_mocks(
        global_fused=False, student_fused=False, teacher_fused=False
    )
    mock_global.distill_beta = 0.1
    mock_global.distill_layer_indices = [0, 2]
    mock_student_cfg.distill_beta = 0.1
    mock_student_cfg.scan_layers = False
    mock_teacher_cfg.scan_layers = False
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    train_distill.main(["train_distill.py", "config.yml"])

    teacher_call = mock_pyconfig_init.call_args_list[2]
    self.assertEqual(
        teacher_call.kwargs,
        {
            "load_parameters_path": "gs://teacher",
            "distill_beta": 0.1,
            "distill_layer_indices": [0, 2],
            "distill_fused_lm_head": False,
            "distill_share_frozen_teacher_weights": False,
            "distill_offload_unshared_teacher_params": False,
            "distill_save_trainable_params_only": False,
            "distill_skip_optimizer_checkpoint": False,
            "distill_checkpoint_steps": [],
            "distill_donate_model": False,
            "distill_skip_grad_norm": False,
            "distill_offline_grpo_advantages_path": "",
        },
    )
    mock_train.assert_called_once_with(mock_student_cfg, mock_teacher_cfg, False, None)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_preserves_explicit_teacher_distill_layer_indices(
      self, mock_pyconfig_init, unused_mock_pathways, mock_train
  ):
    """main() preserves an explicit teacher_overrides['distill_layer_indices'] instead of overwriting it."""
    mock_global, mock_student_cfg, mock_teacher_cfg = self._make_fused_main_mocks(
        global_fused=False,
        student_fused=False,
        teacher_fused=False,
        teacher_overrides={"load_parameters_path": "gs://teacher", "distill_layer_indices": [1, 3]},
    )
    mock_global.distill_beta = 0.1
    mock_global.distill_layer_indices = [0, 2]
    mock_student_cfg.distill_beta = 0.1
    mock_student_cfg.scan_layers = False
    mock_teacher_cfg.scan_layers = False
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    train_distill.main(["train_distill.py", "config.yml"])

    teacher_call = mock_pyconfig_init.call_args_list[2]
    self.assertEqual(teacher_call.kwargs["distill_layer_indices"], [1, 3])
    mock_train.assert_called_once_with(mock_student_cfg, mock_teacher_cfg, False, None)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_rejects_feature_distillation_with_mixed_scan_layers(
      self, mock_pyconfig_init, unused_mock_pathways, mock_train
  ):
    """Scanned and unscanned models produce different feature kinds, so mixing them is rejected."""
    mock_global = mock.Mock()
    mock_global.student_overrides = {}
    mock_global.teacher_overrides = {"load_parameters_path": "gs://teacher"}
    mock_global.offline_data_dir = None
    mock_global.base_output_directory = ""
    mock_global.run_name = ""
    mock_global.distill_layer_indices = None
    mock_global.distill_fused_lm_head = False
    batch_cfg = {
        "per_device_batch_size": 1,
        "max_target_length": 16,
        "gradient_accumulation_steps": 1,
        "distill_fused_lm_head": False,
    }
    mock_student_cfg = mock.Mock(distill_beta=0.1, scan_layers=False, **batch_cfg)
    mock_teacher_cfg = mock.Mock(scan_layers=True, **batch_cfg)
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]
    with self.assertRaisesRegex(ValueError, "same scan_layers"):
      train_distill.main(["train_distill.py", "config.yml"])
    mock_train.assert_not_called()

  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_requires_teacher_checkpoint_path_online(self, mock_pyconfig_init, _mock_pathways):
    """A CLI load_parameters_path (the student's) does not satisfy the teacher checkpoint requirement."""
    mock_global = mock.Mock()
    mock_global.student_overrides = {}
    mock_global.teacher_overrides = {}
    mock_global.offline_data_dir = None
    mock_global.base_output_directory = ""
    mock_global.run_name = ""
    mock_pyconfig_init.side_effect = [mock_global, mock.Mock()]
    with self.assertRaisesRegex(ValueError, "Teacher model path is missing"):
      train_distill.main(["train_distill.py", "config.yml", "load_parameters_path=gs://student"])

  @mock.patch.object(distillation_utils, "calculate_distillation_tflops_per_device", return_value=(0.0, 0.0, 0.0))
  def test_student_freeze_param_filter(self, _mock_tflops):
    """Verifies that student_freeze_param_filter correctly freezes specified parameters."""

    # 1. Setup a dummy model with multiple layers
    class DummyModel(nnx.Module):
      """Minimal two-layer module with a non-param state counter."""

      def __init__(self):
        self.layer1 = nnx.Linear(in_features=2, out_features=2, rngs=nnx.Rngs(0))
        self.layer2 = nnx.Linear(in_features=2, out_features=2, rngs=nnx.Rngs(1))
        self.forward_calls = nnx.BatchStat(jnp.array(0, dtype=jnp.int32))

      def __call__(self, input_tokens, **kwargs):
        self.forward_calls.set_value(self.forward_calls.get_value() + 1)
        # Apply layers
        return self.layer2(self.layer1(input_tokens))

    student = DummyModel()
    teacher = DummyModel()
    model_bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)

    # Snapshot initial weights
    initial_layer1_weights = student.layer1.kernel.get_value().copy()
    initial_layer2_weights = student.layer2.kernel.get_value().copy()

    # 2. Setup freeze filter (freeze layer1, train layer2)
    def freeze_filter(path):
      path_str = "/".join(str(p) for p in path)
      return "layer1" in path_str

    # 3. Setup Strategy and TrainingConfig
    strategy = mock.Mock()
    strategy.compute_loss.side_effect = lambda s_out, t_out, labels, step=None: (jnp.sum(s_out.logits), {"aux": 1.0})
    strategy.create_labels.return_value = None
    strategy.student_forward_fn = lambda model, **kw: distillation_utils.DistillationForwardOutput(
        logits=model(kw["input_tokens"])
    )
    strategy.teacher_forward_fn = lambda model, **kw: distillation_utils.DistillationForwardOutput(
        logits=model(kw["input_tokens"])
    )

    # pylint: disable=import-outside-toplevel
    from tunix.sft import peft_trainer

    train_config = peft_trainer.TrainingConfig(
        max_steps=1,
        eval_every_n_steps=0,
        # checkpointing_options=ocp.CheckpointManagerOptions(create=False),
        gradient_accumulation_steps=1,
    )

    # 4. Initialize Trainer
    trainer = train_distill.MaxTextDistillationTrainer(
        model=model_bundle,
        strategy=strategy,
        optimizer=optax.sgd(0.1),
        training_config=train_config,
        student_config=mock.Mock(distill_kl_early_stop_enable=False),
        teacher_config=mock.Mock(),
        student_freeze_param_filter=freeze_filter,
    )
    trainer._lora_enabled = False
    trainer.is_managed_externally = True

    trainer = trainer.with_gen_model_input_fn(
        lambda batch: {
            "input_tokens": batch["input_tokens"],
            "positions": None,
            "attention_mask": None,
            "decoder_segment_ids": None,
            "targets": None,
            "teacher_output": distillation_utils.DistillationForwardOutput(logits=jnp.ones((1, 2))),
        }
    )

    dummy_batch = {"input_tokens": jnp.ones((1, 2))}

    # 5. Execute Pass
    trainer._train_step(model_bundle, trainer.optimizer, None, dummy_batch)

    # 6. Verify layer1 is unchanged (frozen)
    np.testing.assert_allclose(
        student.layer1.kernel.get_value(),
        initial_layer1_weights,
        err_msg="layer1 weights should be frozen and remain unchanged.",
    )

    # Verify layer2 has changed (trained) and non-param state (forward_calls) propagated.
    is_layer2_unchanged = np.allclose(student.layer2.kernel.get_value(), initial_layer2_weights)
    self.assertFalse(is_layer2_unchanged, msg="layer2 weights should have updated.")
    self.assertEqual(int(student.forward_calls.get_value()), 1)

  def test_save_run_manifest_writes_files(self):
    """Verifies _save_run_manifest copies the source YAML and writes command.sh."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      source_yml = os.path.join(tmp_dir, "my_distill.yml")
      with open(source_yml, "w", encoding="utf-8") as f:
        f.write("# example config\nsteps: 10\n")

      config = mock.Mock()
      config.base_output_directory = tmp_dir
      config.run_name = "test_run"
      argv = ["train_distill.py", source_yml, "steps=20", "learning_rate=1e-4"]

      train_distill._save_run_manifest(argv, config)  # pylint: disable=protected-access

      out_dir = os.path.join(tmp_dir, "test_run")
      saved_yml = os.path.join(out_dir, "distillation.yml")
      saved_cmd = os.path.join(out_dir, "command.sh")
      self.assertTrue(os.path.exists(saved_yml))
      self.assertTrue(os.path.exists(saved_cmd))
      with open(saved_yml, encoding="utf-8") as f:
        self.assertIn("steps: 10", f.read())
      with open(saved_cmd, encoding="utf-8") as f:
        command = f.read()
      self.assertIn("distillation.yml", command)
      self.assertIn("steps=20", command)
      self.assertIn("learning_rate=1e-4", command)

  def test_save_run_manifest_swallows_errors(self):
    """Verifies _save_run_manifest does not raise if the source YAML is missing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      config = mock.Mock()
      config.base_output_directory = tmp_dir
      config.run_name = "test_run"
      argv = ["train_distill.py", "/does/not/exist.yml"]
      # Must not raise — failures here should not kill training.
      train_distill._save_run_manifest(argv, config)  # pylint: disable=protected-access

  def _run_train_distill_with_goodput(self, enable_goodput_recording: bool):
    """Helper to run train_distill with mocked components and goodput_recorder."""
    devices = jax.devices()[:1]
    mock_recorder = mock.MagicMock()

    mock_student_cfg = mock.Mock()
    mock_student_cfg.vocab_size = 32000
    mock_student_cfg.mesh_axes = ("data",)
    mock_student_cfg.dataset_type = "grain"
    mock_student_cfg.data_sharding = ("fsdp",)
    mock_student_cfg.learning_rate = 1e-4
    mock_student_cfg.warmup_steps_fraction = 0.1
    mock_student_cfg.learning_rate_final_fraction = 0.1
    mock_student_cfg.steps = 10
    mock_student_cfg.checkpoint_period = 5
    mock_student_cfg.gradient_clipping_threshold = 0.0
    mock_student_cfg.eval_interval = -1
    mock_student_cfg.gradient_accumulation_steps = 1
    mock_student_cfg.global_batch_size = 8
    mock_student_cfg.distill_temperature = 1.0
    mock_student_cfg.distill_alpha = 0.5
    mock_student_cfg.distill_beta = 0.0
    mock_student_cfg.distill_layer_indices = None
    mock_student_cfg.distill_feature_loss_type = "cosine"
    mock_student_cfg.distill_fused_lm_head = False
    mock_student_cfg.use_sft = False
    mock_student_cfg.enable_dropout = False
    mock_student_cfg.learn_to_init_mode = False
    mock_student_cfg.distill_weights_copy_map = {}
    mock_student_cfg.distill_student_weights_share_map = {}
    mock_student_cfg.get_keys.return_value = {}
    mock_student_cfg.student_params_to_update = []
    mock_student_cfg.distill_alpha_end = None
    mock_student_cfg.distill_alpha_schedule = "constant"
    mock_student_cfg.distill_temperature_end = None
    mock_student_cfg.distill_temperature_schedule = "constant"
    mock_student_cfg.distill_beta_end = None
    mock_student_cfg.distill_beta_schedule = "constant"
    mock_student_cfg.distill_reverse_kl_weight = 0.0
    mock_student_cfg.distill_grpo_clip_eps = 0.2
    mock_student_cfg.distill_grpo_kl_weight = 0.25
    mock_student_cfg.distill_grpo_pos_only_kl = True
    mock_student_cfg.distill_grpo_seq_norm = True
    mock_student_cfg.distill_grpo_neg_tail_tokens = 128
    mock_student_cfg.distill_grpo_stop_token_ids = [1, 106]
    mock_student_cfg.distill_offline_grpo_advantages_path = ""
    mock_student_cfg.max_num_checkpoints_to_keep = 1
    mock_student_cfg.async_checkpointing = False
    mock_student_cfg.profiler = "none"
    mock_student_cfg.tensorboard_dir = ""
    mock_student_cfg.checkpoint_dir = ""
    mock_student_cfg.log_period = 10
    mock_student_cfg.save_checkpoint_on_completion = False
    mock_student_cfg.logical_axis_rules = []
    mock_student_cfg.enable_goodput_recording = enable_goodput_recording
    mock_student_cfg.monitor_goodput = False
    mock_student_cfg.goodput_job_name = "test-distill-job"
    mock_student_cfg.run_name = "test-distill-run"
    mock_student_cfg.optimizer_device_resident_gib = 0.0

    mock_teacher_cfg = mock.Mock()
    mock_teacher_cfg.vocab_size = 32000
    mock_teacher_cfg.distill_fused_lm_head = False

    def fake_create_recorder(cfg):
      return mock_recorder if cfg.enable_goodput_recording else None

    with (
        mock.patch.object(train_distill, "create_goodput_recorder", side_effect=fake_create_recorder),
        mock.patch.object(train_distill.maxtext_utils, "create_device_mesh", return_value=np.array(devices)),
        mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)),
        mock.patch.object(train_distill, "get_maxtext_model", return_value=mock.Mock()),
        mock.patch.object(train_distill.input_pipeline_interface, "create_data_iterator", return_value=(None, None)),
        mock.patch.object(train_distill, "MaxTextDistillationTrainer") as mock_trainer_cls,
    ):
      mock_trainer_instance = mock_trainer_cls.return_value
      mock_trainer_instance._train_steps = 0
      mock_trainer_instance.with_gen_model_input_fn.return_value = mock_trainer_instance

      def fake_train(train_iter, eval_iter):  # pylint: disable=unused-argument
        hooks_arg = mock_trainer_instance.with_training_hooks.call_args[0][0]
        self.assertIsInstance(hooks_arg, train_distill.GoodputTrainingHooks)
        hooks_arg.on_train_start(mock.Mock(train_steps=0))
        hooks_arg.on_train_step_start(mock.Mock(train_steps=0))
        hooks_arg.on_train_step_end(mock.Mock(train_steps=1), train_step=1, train_loss=1.0)
        hooks_arg.on_train_step_start(mock.Mock(train_steps=1))
        hooks_arg.on_train_step_end(mock.Mock(train_steps=2), train_step=2, train_loss=0.8)
        hooks_arg.on_train_end(mock.Mock(train_steps=2))

      mock_trainer_instance.train.side_effect = fake_train

      train_distill.train_distill(mock_student_cfg, mock_teacher_cfg, is_offline=True, offline_data_dir="gs://dummy")

    return mock_recorder

  def test_train_distill_goodput_enabled(self):
    """Verifies train_distill with enable_goodput_recording=True records lifecycle and step events."""
    mock_recorder = self._run_train_distill_with_goodput(enable_goodput_recording=True)
    mock_recorder.record_job_start_time.assert_called_once()
    mock_recorder.record_tpu_init_start_time.assert_called_once()
    mock_recorder.record_tpu_init_end_time.assert_called_once()
    mock_recorder.record_training_preparation_start_time.assert_called_once()
    mock_recorder.record_training_preparation_end_time.assert_called_once()
    self.assertEqual(mock_recorder.record_step_start_time.call_args_list, [mock.call(0), mock.call(1)])
    mock_recorder.record_job_end_time.assert_called_once()

  def test_train_distill_goodput_disabled(self):
    """Verifies train_distill with enable_goodput_recording=False performs zero recorder calls."""
    mock_recorder = self._run_train_distill_with_goodput(enable_goodput_recording=False)
    self.assertEqual(len(mock_recorder.method_calls), 0)

  def test_train_distill_rejects_student_optimizer_device_resident_gib(self):
    student_cfg = SimpleNamespace(optimizer_device_resident_gib=0.5)
    with self.assertRaisesRegex(ValueError, "Distillation does not support optimizer_device_resident_gib"):
      train_distill.train_distill(student_cfg, SimpleNamespace())

  def test_validate_config_rejects_dp_sft(self):
    valid = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        gradient_accumulation_steps=1,
        use_dp_sft=False,
    )
    dp_cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        gradient_accumulation_steps=1,
        use_dp_sft=True,
    )
    with self.assertRaisesRegex(ValueError, "use_dp_sft=True is not supported in train_distill.py"):
      train_distill.validate_config(dp_cfg, valid, is_offline=False)
    with self.assertRaisesRegex(ValueError, "use_dp_sft=True is not supported in train_distill.py"):
      train_distill.validate_config(valid, dp_cfg, is_offline=False)
    # Offline mode skips teacher validation.
    train_distill.validate_config(valid, dp_cfg, is_offline=True)
    # An unset use_dp_sft on a Mock returns a truthy child Mock, not True.
    train_distill.validate_config(mock.Mock(gradient_accumulation_steps=1), mock.Mock(), is_offline=False)

  def test_validate_config_rejects_load_balanced_cp(self):

    def _cfg(**overrides):
      defaults = {
          "context_parallel_load_balance": True,
          "ici_context_parallelism": 1,
          "dcn_context_parallelism": 1,
          "context_sharding": "context",
          "optimizer_device_resident_gib": 0.0,
          "gradient_accumulation_steps": 1,
          "use_tunix_gradient_accumulation": True,
      }
      return SimpleNamespace(**{**defaults, **overrides})

    train_distill.validate_config(_cfg(), _cfg(), is_offline=False)
    train_distill.validate_config(
        _cfg(context_parallel_load_balance=False, ici_context_parallelism=2),
        _cfg(context_parallel_load_balance=False, ici_context_parallelism=2),
        is_offline=False,
    )
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      train_distill.validate_config(_cfg(ici_context_parallelism=2), _cfg(), is_offline=False)
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      train_distill.validate_config(_cfg(), _cfg(ici_context_parallelism=2), is_offline=False)
    # Offline mode skips teacher validation.
    train_distill.validate_config(_cfg(), _cfg(ici_context_parallelism=2), is_offline=True)
    # Post-mesh auto CP (-1) > 1 raises.
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      train_distill.validate_config(
          _cfg(ici_context_parallelism=-1),
          _cfg(),
          is_offline=True,
          mesh=SimpleNamespace(shape={"context": 2}),
      )

    # End-to-end: train_distill fails after mesh setup before loading any models.
    student_cfg = _cfg(
        vocab_size=32000,
        enable_goodput_recording=False,
        monitor_goodput=False,
        mesh_axes=("context",),
        ici_context_parallelism=2,
    )
    teacher_cfg = _cfg(vocab_size=32000)
    fake_devices = [mock.Mock(), mock.Mock()]
    with (
        mock.patch.object(train_distill.jax, "devices", return_value=fake_devices),
        mock.patch.object(train_distill.maxtext_utils, "create_device_mesh", return_value=np.array(fake_devices)),
        mock.patch.object(train_distill.jax.sharding, "Mesh", return_value=SimpleNamespace(shape={"context": 2})),
        mock.patch.object(train_distill, "get_maxtext_model") as mock_get_model,
    ):
      with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
        train_distill.train_distill(student_cfg, teacher_cfg, is_offline=False)
      mock_get_model.assert_not_called()

  def test_build_training_components_uses_2d_input_data_sharding(self):
    config_path = get_test_config_path("post_train/distillation.yml")
    with tempfile.TemporaryDirectory() as tmp_dir:
      student_cfg = pyconfig.initialize(
          [
              "train_distill.py",
              config_path,
              f"base_output_directory={tmp_dir}",
              "run_name=test_sharding",
              "skip_jax_distributed_system=True",
              "steps=10",
          ]
      )
      teacher_cfg = pyconfig.initialize(
          [
              "train_distill.py",
              config_path,
              f"base_output_directory={tmp_dir}",
              "run_name=test_sharding",
              "skip_jax_distributed_system=True",
              "steps=10",
          ]
      )
      if jax.device_count() >= 4:
        mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "context"))
        expected_spec = ("fsdp", "context")
      else:
        mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
        expected_spec = tuple(sharding.get_input_data_sharding(student_cfg, mesh).spec)

      with mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)):
        _, _, train_cfg = train_distill.build_training_components(student_cfg, teacher_cfg, mesh=mesh)
      self.assertEqual(train_cfg.data_sharding_axis, expected_spec)

  def test_reverse_kl_weight_config_validation(self):
    """distill_reverse_kl_weight rejects offline_data_dir and out-of-range values on MaxTextConfig and RLConfig."""
    config_path = get_test_config_path()
    with self.subTest(name="maxtext_offline_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_reverse_kl_weight"):
        pyconfig.initialize(
            [
                "train_distill.py",
                config_path,
                "skip_jax_distributed_system=True",
                "distill_reverse_kl_weight=0.5",
                "offline_data_dir=/tmp/offline",
            ]
        )
    with self.subTest(name="maxtext_out_of_range_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_reverse_kl_weight"):
        pyconfig.initialize(
            [
                "train_distill.py",
                config_path,
                "skip_jax_distributed_system=True",
                "distill_reverse_kl_weight=1.5",
            ]
        )
    with self.subTest(name="rl_config_offline_rejected"):
      with self.assertRaisesRegex(ValueError, "distill_reverse_kl_weight"):
        config_types.RLConfig(
            run_name="rl_reverse_kl_test",
            model_name="qwen3-4b",
            distill_reverse_kl_weight=0.5,
            offline_data_dir="/tmp/offline",
        )


class ForwardIntermediatePopTest(parameterized.TestCase):
  """Tests for unconditional nnx.Intermediate popping in model_forward_fn."""

  class _NestedMoEBlock(nnx.Module):

    def __init__(self):
      self.linear = nnx.Linear(2, 4, rngs=nnx.Rngs(0))

    def __call__(self, x):
      self.sow(nnx.Intermediate, "moe_has_overflow", jnp.array([True]))
      self.sow(nnx.Intermediate, "moe_lb_loss", jnp.array([0.25]))
      return self.linear(x)

  class _DummyMoEModel(nnx.Module):

    def __init__(self):
      self.moe = ForwardIntermediatePopTest._NestedMoEBlock()

    def __call__(self, decoder_input_tokens, **kwargs):
      del kwargs
      return self.moe(decoder_input_tokens.astype(jnp.float32))

  class _DummyFeatureAttention(nnx.Module):

    def sow_features(self, features):
      self.sow(nnx.Intermediate, "out_projection_activations", features)

  class _DummyFeatureLayer(nnx.Module):

    def __init__(self):
      self.self_attention = ForwardIntermediatePopTest._DummyFeatureAttention()

  class _DummyFeatureDecoder(nnx.Module):
    """Minimal decoder exposing block_boundary or scanned out_projection activations."""

    def __init__(self, scan_layers: bool):
      self._scan_layers = scan_layers
      self.layer = ForwardIntermediatePopTest._DummyFeatureLayer()

    def get_layers(self):
      return [self.layer]

    def emit_features(self, features):
      if self._scan_layers:
        self.layer.self_attention.sow_features(features)
      else:
        self.sow(nnx.Intermediate, "block_boundary_activations", features)

  class _DummyFeatureAndMoEModel(nnx.Module):
    """Model that sows both feature-distillation activations and MoE intermediates."""

    def __init__(self, scan_layers: bool, features: jax.Array):
      self.decoder = ForwardIntermediatePopTest._DummyFeatureDecoder(scan_layers=scan_layers)
      self.moe = ForwardIntermediatePopTest._NestedMoEBlock()
      self._features = features

    def __call__(self, decoder_input_tokens, **kwargs):
      del kwargs
      self.decoder.emit_features(self._features)
      return self.moe(decoder_input_tokens.astype(jnp.float32))

  def test_model_forward_fn_pops_intermediates_without_lb_loss(self):
    """model_forward_fn clears nnx.Intermediate nodes even when load_balance_loss_weight is 0."""
    model = self._DummyMoEModel()
    cfg = mock.Mock(enable_dropout=False, distill_beta=0.0, num_experts=8, load_balance_loss_weight=0.0)

    out = train_distill.create_forward_fn(cfg)(
        model, input_tokens=jnp.ones((1, 2), jnp.int32), positions=None, attention_mask=None
    )

    with self.subTest(name="moe_lb_loss_none"):
      self.assertIsNone(out.moe_lb_loss)
    with self.subTest(name="intermediates_cleared"):
      self.assertEqual(jax.tree_util.tree_leaves(nnx.state(model, nnx.Intermediate)), [])

  def test_model_forward_fn_collects_and_pops_intermediates_with_lb_loss(self):
    """model_forward_fn collects moe_lb_loss and clears all nnx.Intermediate nodes when weight > 0."""
    model = self._DummyMoEModel()
    cfg = mock.Mock(enable_dropout=False, distill_beta=0.0, num_experts=8, load_balance_loss_weight=0.1)

    out = train_distill.create_forward_fn(cfg)(
        model, input_tokens=jnp.ones((1, 2), jnp.int32), positions=None, attention_mask=None
    )

    with self.subTest(name="moe_lb_loss_value"):
      self.assertAlmostEqual(float(out.moe_lb_loss), 0.25, places=5)
    with self.subTest(name="intermediates_cleared"):
      self.assertEqual(jax.tree_util.tree_leaves(nnx.state(model, nnx.Intermediate)), [])

  def test_model_forward_fn_cached_partial_jit_two_steps_no_graph_mutation(self):
    """Two steps of nnx.cached_partial(nnx.jit(...), model) succeed without graph-mutation errors."""
    model = self._DummyMoEModel()
    cfg = mock.Mock(enable_dropout=False, distill_beta=0.0, num_experts=8, load_balance_loss_weight=0.0)
    forward_fn = train_distill.create_forward_fn(cfg)

    @nnx.jit
    def step(m, tokens):
      return forward_fn(m, input_tokens=tokens, positions=None, attention_mask=None).logits

    cached_step = nnx.cached_partial(step, model)

    out_step1 = cached_step(jnp.ones((1, 2), jnp.int32))
    out_step2 = cached_step(jnp.full((1, 2), 2, jnp.int32))

    with self.subTest(name="step1_shape"):
      self.assertEqual(out_step1.shape, (1, 4))
    with self.subTest(name="step2_shape"):
      self.assertEqual(out_step2.shape, (1, 4))
    with self.subTest(name="intermediates_cleared"):
      self.assertEqual(jax.tree_util.tree_leaves(nnx.state(model, nnx.Intermediate)), [])

  @parameterized.named_parameters(
      {
          "testcase_name": "unscanned_block_boundary",
          "scan_layers": False,
          "distill_layer_indices": [0],
          "expected_preselected": True,
      },
      {
          "testcase_name": "scanned_out_projection",
          "scan_layers": True,
          "distill_layer_indices": None,
          "expected_preselected": False,
      },
  )
  def test_model_forward_fn_preserves_feature_activations_and_clears_leftover_intermediates(
      self, scan_layers, distill_layer_indices, expected_preselected
  ):
    """Feature distillation activations are returned while leftover MoE intermediates are popped."""
    expected_features = jnp.arange(8, dtype=jnp.float32).reshape(1, 2, 4)
    model = self._DummyFeatureAndMoEModel(scan_layers=scan_layers, features=expected_features)
    cfg = mock.Mock(
        enable_dropout=False,
        distill_beta=0.5,
        scan_layers=scan_layers,
        distill_layer_indices=distill_layer_indices,
        num_experts=8,
        load_balance_loss_weight=0.0,
    )

    out = train_distill.create_forward_fn(cfg)(
        model, input_tokens=jnp.ones((1, 2), jnp.int32), positions=None, attention_mask=None
    )

    with self.subTest(name="feature_activations_returned"):
      np.testing.assert_allclose(np.asarray(out.out_projection_activations), np.asarray(expected_features))
    with self.subTest(name="features_preselected"):
      self.assertEqual(out.features_preselected, expected_preselected)
    with self.subTest(name="moe_lb_loss_none"):
      self.assertIsNone(out.moe_lb_loss)
    with self.subTest(name="leftover_intermediates_cleared"):
      self.assertEqual(jax.tree_util.tree_leaves(nnx.state(model, nnx.Intermediate)), [])


# pylint: disable=protected-access
class ShardOptimizerTest(parameterized.TestCase):
  """Tests for MaxTextDistillationTrainer._shard_optimizer."""

  class _ShardedModel(nnx.Module):
    """Minimal module with sharded float32, optional frozen, and optional bf16 params."""

    def __init__(self, *, include_frozen: bool = False, include_bf16: bool = False, include_same: bool = False):
      self.weight = nnx.Param(
          jnp.arange(16, dtype=jnp.float32).reshape(4, 4),
          out_sharding=("data", "model"),
      )
      if include_frozen:
        self.frozen = nnx.Param(
            jnp.ones((4, 4), dtype=jnp.float32),
            out_sharding=("data", "model"),
        )
      if include_bf16:
        self.bf16_weight = nnx.Param(
            jnp.ones((4, 4), dtype=jnp.bfloat16),
            out_sharding=("data", "model"),
        )
      if include_same:
        self.same_weight = nnx.Param(
            jnp.full((4, 4), 2.0, dtype=jnp.float32),
            out_sharding=("model", "data"),
        )

  @staticmethod
  def _make_trainer(optimizer, grad_accumulator):
    # pylint: disable=no-value-for-parameter
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.optimizer = optimizer
    trainer.grad_accumulator = grad_accumulator
    return trainer

  def _make_mesh_2x2(self) -> jax.sharding.Mesh:
    self.assertGreaterEqual(jax.device_count(), 4, "Multi-device sharding tests require at least 4 JAX devices.")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "model"))

  @staticmethod
  def _patch_non_addressable_shardings(non_addressable: set[jax.sharding.NamedSharding]):
    """Patches NamedSharding.is_fully_addressable to False for shardings in `non_addressable`."""
    orig_prop = jax.sharding.NamedSharding.is_fully_addressable

    def _is_fully_addressable(sharding_self):
      if sharding_self in non_addressable:
        return False
      return orig_prop.fget(sharding_self)

    return mock.patch.object(jax.sharding.NamedSharding, "is_fully_addressable", property(_is_fully_addressable))

  def _assert_leaf_shardings_by_ndim(self, tree, sharded_target, replicated_target):
    """Asserts every array leaf has sharded_target (ndim > 0) or replicated_target (ndim == 0)."""
    mismatches = []
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
      if not isinstance(leaf, jax.Array):
        continue
      expected = replicated_target if leaf.ndim == 0 else sharded_target
      if leaf.sharding != expected:
        mismatches.append(f"{jax.tree_util.keystr(path)}: got {leaf.sharding}, expected {expected}")
    if mismatches:
      self.fail("Sharding mismatches:\n" + "\n".join(mismatches))

  def _assert_no_object_in(self, actual_items, forbidden_items):
    """Asserts none of `forbidden_items` appear by identity in `actual_items`."""
    found = [i for i, item in enumerate(forbidden_items) if any(x is item for x in actual_items)]
    if found:
      self.fail(f"Forbidden items unexpectedly passed at indices {found}.")

  def test_shard_optimizer_real_4_device_mesh_shards_opt_state_and_replicates_scalars(self):
    """_shard_optimizer shards annotated opt_state/grads on a 2x2 mesh and replicates scalars."""
    mesh = self._make_mesh_2x2()
    model = self._ShardedModel()
    optimizer = nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=True)
    trainer = self._make_trainer(optimizer, grad_acc)
    sharded_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    replicated_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    trainer._shard_optimizer(mesh)

    opt_state = nnx.state(trainer.optimizer, nnx.optimizer.OptState)
    with self.subTest(name="opt_state_leaves"):
      self._assert_leaf_shardings_by_ndim(opt_state, sharded_target, replicated_target)
    with self.subTest(name="optimizer_step_replicated"):
      self.assertEqual(trainer.optimizer.step[...].sharding, replicated_target)
    with self.subTest(name="grad_accumulator_grads"):
      self._assert_leaf_shardings_by_ndim(trainer.grad_accumulator.grads, sharded_target, replicated_target)
    with self.subTest(name="grad_accumulator_denom_replicated"):
      self.assertEqual(trainer.grad_accumulator.denom[...].sharding, replicated_target)

  def test_shard_optimizer_real_4_device_jit_reshards_multihost_array(self):
    """_shard_optimizer reshards a real 4-device array via jax.jit with exact numerical equality."""
    mesh = self._make_mesh_2x2()
    src_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "model"))
    dst_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)

    class _RowShardedModel(nnx.Module):

      def __init__(self):
        self.weight = nnx.Param(jnp.zeros((4, 4), dtype=jnp.float32), out_sharding=("data", None))

    model = _RowShardedModel()
    optimizer = nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)
    real_arr = jax.device_put(expected, src_sharding)
    optimizer.opt_state[0].mu["weight"].set_value(real_arr)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=False)
    trainer = self._make_trainer(optimizer, grad_acc)

    with (
        self._patch_non_addressable_shardings({src_sharding}),
        mock.patch.object(jax, "jit", wraps=jax.jit) as mock_jit,
        mock.patch.object(
            train_distill.peft_trainer.sharding_utils,
            "place_array_on_target",
            wraps=train_distill.peft_trainer.sharding_utils.place_array_on_target,
        ) as mock_place,
    ):
      trainer._shard_optimizer(mesh)

    resharded = trainer.optimizer.opt_state[0].mu["weight"][...]
    placed_inputs = [call.args[0] for call in mock_place.call_args_list]
    with self.subTest(name="jit_called_once"):
      mock_jit.assert_called_once()
      self.assertEqual(mock_jit.call_args.kwargs["out_shardings"], dst_sharding)
    with self.subTest(name="updated_sharding"):
      self.assertEqual(resharded.sharding, dst_sharding)
    with self.subTest(name="numerical_equality"):
      np.testing.assert_array_equal(np.asarray(resharded), expected)
    with self.subTest(name="bypassed_place_array_on_target"):
      self._assert_no_object_in(placed_inputs, [real_arr])

  def test_shard_optimizer_reshards_non_addressable_leaves_in_optimizer_and_grads(self):
    """_shard_optimizer reshards non-addressable leaves in both optimizer and grads with per-call jit reuse."""
    mesh = self._make_mesh_2x2()
    mismatched_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "model"))
    target_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    same_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("model", "data"))

    model = self._ShardedModel(include_same=True)
    optimizer = nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=True)

    opt_mu_vals = np.arange(16, dtype=np.float32).reshape(4, 4)
    grad_vals = np.arange(16, 32, dtype=np.float32).reshape(4, 4)
    same_vals = np.full((4, 4), 7.0, dtype=np.float32)

    opt_reshard_arr = jax.device_put(opt_mu_vals, mismatched_sharding)
    grad_reshard_arr = jax.device_put(grad_vals, mismatched_sharding)
    same_shard_arr = jax.device_put(same_vals, same_sharding)
    addr_nu_arr = optimizer.opt_state[0].nu["weight"][...]

    optimizer.opt_state[0].mu["weight"].set_value(opt_reshard_arr)
    optimizer.opt_state[0].mu["same_weight"].set_value(same_shard_arr)
    grad_acc.grads["weight"].set_value(grad_reshard_arr)
    trainer = self._make_trainer(optimizer, grad_acc)

    reshard_invocations = []
    real_jit = jax.jit

    def _counting_jit(*args, **kwargs):
      fn = real_jit(*args, **kwargs)

      def _wrapped(arr):
        reshard_invocations.append(arr)
        return fn(arr)

      return _wrapped

    with (
        self._patch_non_addressable_shardings({mismatched_sharding, same_sharding}),
        mock.patch.object(jax, "jit", side_effect=_counting_jit) as mock_jit,
        mock.patch.object(
            train_distill.peft_trainer.sharding_utils,
            "place_array_on_target",
            wraps=train_distill.peft_trainer.sharding_utils.place_array_on_target,
        ) as mock_place,
    ):
      trainer._shard_optimizer(mesh)

    placed_inputs = [call.args[0] for call in mock_place.call_args_list]
    updated_opt_mu = trainer.optimizer.opt_state[0].mu["weight"][...]
    updated_grad = trainer.grad_accumulator.grads["weight"][...]
    with self.subTest(name="jit_shared_for_same_target"):
      mock_jit.assert_called_once()
      self.assertEqual(mock_jit.call_args.kwargs["out_shardings"], target_sharding)
      self.assertLen(reshard_invocations, 2)
    with self.subTest(name="optimizer_updated_with_resharded_array"):
      self.assertEqual(updated_opt_mu.sharding, target_sharding)
      np.testing.assert_array_equal(np.asarray(updated_opt_mu), opt_mu_vals)
    with self.subTest(name="grad_updated_with_resharded_array"):
      self.assertEqual(updated_grad.sharding, target_sharding)
      np.testing.assert_array_equal(np.asarray(updated_grad), grad_vals)
    with self.subTest(name="matching_non_addressable_leaf_preserved"):
      self.assertIs(trainer.optimizer.opt_state[0].mu["same_weight"][...], same_shard_arr)
    with self.subTest(name="addressable_placed_and_non_addressable_bypassed"):
      self.assertTrue(any(x is addr_nu_arr for x in placed_inputs))
      self._assert_no_object_in(placed_inputs, [opt_reshard_arr, grad_reshard_arr, same_shard_arr])

  def test_shard_optimizer_empty_mesh_is_noop(self):
    """_shard_optimizer returns early without touching optimizer or grads when mesh is empty."""
    model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)
    orig_grad = jnp.ones((2, 2))
    grad_acc = mock.Mock(grads={"kernel": orig_grad}, denom=nnx.Variable(jnp.array(0, dtype=jnp.int32)))
    trainer = self._make_trainer(optimizer, grad_acc)
    empty_mesh = Mesh(np.empty((0,), dtype=object), ("data",))

    with (
        mock.patch.object(jax, "jit") as mock_jit,
        mock.patch.object(train_distill.peft_trainer.sharding_utils, "place_array_on_target") as mock_place,
    ):
      trainer._shard_optimizer(empty_mesh)

    with self.subTest(name="jit_not_called"):
      mock_jit.assert_not_called()
    with self.subTest(name="place_not_called"):
      mock_place.assert_not_called()
    with self.subTest(name="grads_unchanged"):
      self.assertIs(trainer.grad_accumulator.grads["kernel"], orig_grad)

  def test_shard_optimizer_empty_grad_accumulator_grads(self):
    """_shard_optimizer handles allocate_grads=False (empty grads dict) while sharding opt_state and denom."""
    mesh = self._make_mesh_2x2()
    model = self._ShardedModel()
    optimizer = nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=False)
    trainer = self._make_trainer(optimizer, grad_acc)
    sharded_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    replicated_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    trainer._shard_optimizer(mesh)

    with self.subTest(name="grads_remain_empty"):
      self.assertEqual(trainer.grad_accumulator.grads, {})
    with self.subTest(name="opt_state_sharded"):
      self._assert_leaf_shardings_by_ndim(
          nnx.state(trainer.optimizer, nnx.optimizer.OptState), sharded_target, replicated_target
      )
    with self.subTest(name="denom_replicated"):
      self.assertEqual(trainer.grad_accumulator.denom[...].sharding, replicated_target)

  def test_shard_optimizer_masked_node_and_frozen_params(self):
    """_shard_optimizer preserves optax.MaskedNode for frozen params and shards trainable opt_state."""
    mesh = self._make_mesh_2x2()
    model = self._ShardedModel(include_frozen=True)
    tx = optax.masked(
        optax.adam(0.1),
        mask=lambda params: jax.tree_util.tree_map_with_path(lambda path, _: path[0].key != "frozen", params),
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=False)
    trainer = self._make_trainer(optimizer, grad_acc)
    sharded_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    replicated_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    trainer._shard_optimizer(mesh)

    inner_state = trainer.optimizer.opt_state.inner_state[0]
    with self.subTest(name="trainable_leaves_sharded_and_scalars_replicated"):
      self._assert_leaf_shardings_by_ndim(
          nnx.state(trainer.optimizer, nnx.optimizer.OptState), sharded_target, replicated_target
      )
    with self.subTest(name="frozen_slot_remains_masked_node"):
      self.assertIsInstance(inner_state.mu["frozen"].get_value(), optax.MaskedNode)

  def test_shard_optimizer_multisteps_gradient_accumulation(self):
    """_shard_optimizer shards optax.MultiSteps inner state and acc_grads and replicates step counters."""
    mesh = self._make_mesh_2x2()
    model = self._ShardedModel()
    optimizer = nnx.Optimizer(model, optax.MultiSteps(optax.adam(0.1), every_k_schedule=4), wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=False)
    trainer = self._make_trainer(optimizer, grad_acc)
    sharded_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    replicated_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    trainer._shard_optimizer(mesh)

    with self.subTest(name="multisteps_opt_state"):
      self._assert_leaf_shardings_by_ndim(
          nnx.state(trainer.optimizer, nnx.optimizer.OptState), sharded_target, replicated_target
      )
    with self.subTest(name="mini_step_replicated"):
      self.assertEqual(trainer.optimizer.opt_state.mini_step[...].sharding, replicated_target)
    with self.subTest(name="gradient_step_replicated"):
      self.assertEqual(trainer.optimizer.opt_state.gradient_step[...].sharding, replicated_target)

  def test_shard_optimizer_zero_dim_kahan_nu_placeholder(self):
    """_shard_optimizer replicates 0-d Kahan nu placeholders for non-bf16 params while sharding bf16 nu."""
    mesh = self._make_mesh_2x2()
    model = self._ShardedModel(include_bf16=True)
    tx = train_distill.optimizers.adam_pax_low_memory(
        learning_rate_fn=0.1,
        beta1=0.9,
        epsilon=1e-8,
        epsilon_root=0.0,
        weight_decay=0.0,
        update_rounding="kahan",
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    grad_acc = train_distill.peft_trainer.GradientAccumulator(model, wrt=nnx.Param, allocate_grads=False)
    trainer = self._make_trainer(optimizer, grad_acc)
    sharded_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", "model"))
    replicated_target = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    trainer._shard_optimizer(mesh)

    with self.subTest(name="all_opt_state_leaves"):
      self._assert_leaf_shardings_by_ndim(
          nnx.state(trainer.optimizer, nnx.optimizer.OptState), sharded_target, replicated_target
      )
    with self.subTest(name="f32_kahan_nu_is_scalar_replicated"):
      f32_nu = trainer.optimizer.opt_state.nu["weight"][...]
      self.assertEqual(f32_nu.ndim, 0)
      self.assertEqual(f32_nu.sharding, replicated_target)
    with self.subTest(name="bf16_kahan_nu_is_sharded"):
      bf16_nu = trainer.optimizer.opt_state.nu["bf16_weight"][...]
      self.assertEqual(bf16_nu.shape, (4, 4))
      self.assertEqual(bf16_nu.sharding, sharded_target)


class ShareFrozenParamsTest(unittest.TestCase):
  """Tests for lti_utils.share_frozen_params."""

  class _Model(nnx.Module):

    def __init__(self, seed):
      self.frozen_a = nnx.Linear(2, 2, rngs=nnx.Rngs(seed))
      self.frozen_b = nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 1))
      self.trainable = nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 2))

  @staticmethod
  def _is_frozen(path):
    return path[0] != "trainable"

  def test_shares_identical_frozen_params_only(self):
    teacher = self._Model(0)
    student = self._Model(0)  # Same seeds -> identical values.
    num_shared = lti_utils.share_frozen_params(student, teacher, self._is_frozen)
    # frozen_a/{kernel,bias} and frozen_b/{kernel,bias}; trainable params are never shared.
    self.assertEqual(num_shared, 4)
    self.assertIs(student.frozen_a.kernel, teacher.frozen_a.kernel)
    self.assertIs(student.frozen_b.bias, teacher.frozen_b.bias)
    self.assertIsNot(student.trainable.kernel, teacher.trainable.kernel)
    # Updating the teacher's shared Variable is visible from the student.
    teacher.frozen_a.kernel.set_value(jnp.ones((2, 2)))
    np.testing.assert_array_equal(student.frozen_a.kernel.get_value(), np.ones((2, 2)))

  def test_skips_mismatched_dtype_shape_and_values(self):
    teacher = self._Model(0)
    student = self._Model(0)
    student.frozen_a.kernel.set_value(student.frozen_a.kernel.get_value().astype(jnp.bfloat16))  # dtype differs
    student.frozen_b.kernel.set_value(jnp.zeros((2, 3)))  # shape differs
    student.frozen_b.bias.set_value(student.frozen_b.bias.get_value() + 1.0)  # values differ
    self.assertEqual(lti_utils.share_frozen_params(student, teacher, self._is_frozen), 1)  # frozen_a/bias only.
    self.assertIs(student.frozen_a.bias, teacher.frozen_a.bias)
    self.assertIsNot(student.frozen_a.kernel, teacher.frozen_a.kernel)
    self.assertIsNot(student.frozen_b.kernel, teacher.frozen_b.kernel)

    different = self._Model(10)  # Different kernels; the zero-initialized biases are still identical.
    self.assertEqual(lti_utils.share_frozen_params(different, teacher, self._is_frozen), 2)
    self.assertIsNot(different.frozen_a.kernel, teacher.frozen_a.kernel)
    self.assertIsNot(different.frozen_b.kernel, teacher.frozen_b.kernel)

  def test_shares_nnx_list_and_detach_protects_teacher_on_update(self):
    """share_frozen_params handles integer-indexed nnx.List; detach_shared_params protects teacher on nnx.update."""

    class _ListModel(nnx.Module):

      def __init__(self, seed):
        self.layers = nnx.List([nnx.Linear(2, 2, rngs=nnx.Rngs(seed)), nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 1))])

    teacher = _ListModel(0)
    teacher.layers[0].kernel.set_metadata("sharding_tag", ("embed", "mlp"))
    student = _ListModel(0)
    self.assertEqual(lti_utils.share_frozen_params(student, teacher, lambda path: path[1] == 0), 2)
    self.assertIs(student.layers[0].kernel, teacher.layers[0].kernel)

    # Detaching before nnx.update preserves Variable metadata and ensures restoring student weights never mutates teacher.
    orig_teacher = np.asarray(teacher.layers[0].kernel.get_value()).copy()
    self.assertEqual(lti_utils.detach_shared_params(student, teacher), 2)
    self.assertIsNot(student.layers[0].kernel, teacher.layers[0].kernel)
    self.assertEqual(student.layers[0].kernel.get_metadata().get("sharding_tag"), ("embed", "mlp"))
    nnx.update(student, jax.tree.map(lambda x: x + 5.0, nnx.state(student, nnx.Param)))
    np.testing.assert_array_equal(np.asarray(teacher.layers[0].kernel.get_value()), orig_teacher)

  def test_shared_frozen_params_work_with_nnx_jit_train_step(self):
    """nnx.split/merge + nnx.jit updates only trainable params while leaving shared frozen teacher params intact."""
    teacher = self._Model(0)
    student = self._Model(0)
    lti_utils.share_frozen_params(student, teacher, self._is_frozen)
    bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)
    orig_frozen = np.asarray(teacher.frozen_a.kernel.get_value()).copy()
    orig_trainable = np.asarray(student.trainable.kernel.get_value()).copy()

    def wrt_filter(path, x):
      return isinstance(x, nnx.Param) and not self._is_frozen(path)

    @nnx.jit
    def step(m, x):
      graphdef, diff, frozen, rest = nnx.split(m.student_model, wrt_filter, nnx.Param, ...)

      def loss_fn(d):
        s = nnx.merge(graphdef, d, frozen, rest, copy=True)
        return jnp.sum(s.trainable(s.frozen_a(x)) ** 2)

      grads = jax.grad(loss_fn)(diff)
      nnx.update(m.student_model, jax.tree.map(lambda p, g: p - 0.1 * g, diff, grads))

    step(bundle, jnp.ones((1, 2)))
    np.testing.assert_array_equal(np.asarray(teacher.frozen_a.kernel.get_value()), orig_frozen)
    self.assertIs(student.frozen_a.kernel, teacher.frozen_a.kernel)
    self.assertFalse(np.allclose(np.asarray(student.trainable.kernel.get_value()), orig_trainable))

  def test_sharing_requires_trainable_subset_config(self):
    with self.assertRaisesRegex(ValueError, "student_params_to_update"):
      pyconfig.initialize(
          ["", get_test_config_path(), "skip_jax_distributed_system=True", "distill_share_frozen_teacher_weights=True"]
      )
    with self.assertRaisesRegex(ValueError, "offline_data_dir"):
      pyconfig.initialize(
          [
              "",
              get_test_config_path(),
              "skip_jax_distributed_system=True",
              "distill_share_frozen_teacher_weights=True",
              "student_params_to_update=['decoder/layers_0/']",
              "offline_data_dir=/tmp/offline",
          ]
      )
    with self.assertRaisesRegex(ValueError, "offline_data_dir"):
      config_types.RLConfig(
          run_name="rl_share_test",
          model_name="qwen3-4b",
          distill_share_frozen_teacher_weights=True,
          student_params_to_update=["decoder/layers_0/"],
          offline_data_dir="/tmp/offline",
      )

  def test_sharing_accepts_student_params_in_student_overrides(self):
    config = pyconfig.initialize(
        ["", get_test_config_path(), "skip_jax_distributed_system=True", "distill_share_frozen_teacher_weights=True"],
        student_overrides={"student_params_to_update": ["decoder/layers_0/"]},
    )
    self.assertTrue(config.distill_share_frozen_teacher_weights)

  def test_sharing_rejects_empty_student_params_in_student_overrides(self):
    with self.assertRaisesRegex(ValueError, "student_params_to_update"):
      pyconfig.initialize(
          ["", get_test_config_path(), "skip_jax_distributed_system=True", "distill_share_frozen_teacher_weights=True"],
          student_overrides={"student_params_to_update": []},
      )

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_disables_sharing_on_teacher_with_yaml_flag_and_cli_params(self, unused_mock_pathways, mock_train):
    """YAML distill_share_frozen_teacher_weights=True with CLI student_params_to_update passes teacher init."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "distill_share_frozen_teacher_weights: true\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "student_params_to_update=['decoder/layers_0/']",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, is_offline, offline_dir = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertTrue(student_cfg.distill_share_frozen_teacher_weights)
    with self.subTest(name="student_params"):
      self.assertEqual(student_cfg.student_params_to_update, ["decoder/layers_0/"])
    with self.subTest(name="teacher_disabled"):
      self.assertFalse(teacher_cfg.distill_share_frozen_teacher_weights)
    with self.subTest(name="online_mode"):
      self.assertFalse(is_offline)
      self.assertIsNone(offline_dir)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_accepts_sharing_with_student_overrides_params(self, unused_mock_pathways, mock_train):
    """CLI distill_share_frozen_teacher_weights=True with student_overrides.student_params_to_update succeeds."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "student_overrides:\n"
          "  student_params_to_update: ['decoder/layers_0/']\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "distill_share_frozen_teacher_weights=True",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertTrue(student_cfg.distill_share_frozen_teacher_weights)
    with self.subTest(name="student_params"):
      self.assertEqual(student_cfg.student_params_to_update, ["decoder/layers_0/"])
    with self.subTest(name="teacher_disabled"):
      self.assertFalse(teacher_cfg.distill_share_frozen_teacher_weights)

  def test_validate_config_rejects_sharing_without_student_params(self):
    base = {
        "context_parallel_load_balance": False,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
        "distill_share_frozen_teacher_weights": True,
        "student_overrides": {"student_params_to_update": ["decoder/layers_0/"]},
        "offline_data_dir": "",
        "gradient_accumulation_steps": 1,
        "use_tunix_gradient_accumulation": True,
    }
    with self.subTest(name="empty_student_params"):
      with self.assertRaisesRegex(ValueError, "student_params_to_update"):
        train_distill.validate_config(SimpleNamespace(**base, student_params_to_update=[]), is_offline=False)
    with self.subTest(name="offline_mode"):
      with self.assertRaisesRegex(ValueError, "offline_data_dir"):
        train_distill.validate_config(
            SimpleNamespace(**base, student_params_to_update=["decoder/layers_0/"]), is_offline=True
        )

  def test_offload_unshared_params_skips_shared_and_enables_post_decoder_offload(self):
    """offload_unshared_params moves unshared params to pinned_host and only flags post-decoder submodules."""

    class _OffloadableSubmodule(nnx.Module):

      def __init__(self, seed):
        self.scale = nnx.Param(jax.random.normal(jax.random.key(seed), (2,)))
        self.parameter_memory_host_offload = False

    class _ModelWithSubmodules(nnx.Module):

      def __init__(self, seed):
        self.frozen_a = nnx.Linear(2, 2, rngs=nnx.Rngs(seed))
        self.trainable = nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 1))
        self.in_proj_qkvz = _OffloadableSubmodule(seed + 2)
        self.decoder_norm = _OffloadableSubmodule(seed + 3)
        self.logits_dense = _OffloadableSubmodule(seed + 4)

    teacher = _ModelWithSubmodules(0)
    student = _ModelWithSubmodules(0)
    lti_utils.share_frozen_params(student, teacher, lambda path: path[0] == "frozen_a")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    named = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    for _, node in nnx.graph.iter_graph(teacher):
      if isinstance(node, nnx.Param):
        node.set_value(jax.device_put(node.get_value(), named))

    offloaded = lti_utils.offload_unshared_params(teacher, student)
    # trainable/{kernel,bias} + in_proj_qkvz/scale + decoder_norm/scale + logits_dense/scale = 5 unshared params.
    with self.subTest(name="offload_count"):
      self.assertEqual(offloaded, 5)
    with self.subTest(name="unshared_in_pinned_host"):
      self.assertEqual(teacher.trainable.kernel.get_value().sharding.memory_kind, "pinned_host")
      self.assertEqual(teacher.decoder_norm.scale.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="shared_stays_on_device"):
      self.assertNotEqual(teacher.frozen_a.kernel.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="post_decoder_flags_enabled"):
      self.assertTrue(teacher.decoder_norm.parameter_memory_host_offload)
      self.assertTrue(teacher.logits_dense.parameter_memory_host_offload)
    with self.subTest(name="internal_layer_flag_unchanged"):
      self.assertFalse(teacher.in_proj_qkvz.parameter_memory_host_offload)

  def test_offload_unshared_params_skips_token_embedder_when_requested(self):
    """Skipping `token_embedder` keeps unshared embeddings on device for `distill_fused_lm_head`."""

    class _Embed(nnx.Module):

      def __init__(self, seed):
        self.embedding = nnx.Param(jax.random.normal(jax.random.key(seed), (4, 2)))
        self.parameter_memory_host_offload = False

    class _Model(nnx.Module):

      def __init__(self, seed):
        self.token_embedder = _Embed(seed)
        self.trainable = nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 1))

    teacher = _Model(0)
    student = _Model(10)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    named = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    for _, node in nnx.graph.iter_graph(teacher):
      if isinstance(node, nnx.Param):
        node.set_value(jax.device_put(node.get_value(), named))

    offloaded = lti_utils.offload_unshared_params(teacher, student, skip_submodules=("token_embedder",))
    with self.subTest(name="offloaded_only_non_embedder"):
      self.assertEqual(offloaded, 2)
      self.assertEqual(teacher.trainable.kernel.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="embedder_stays_on_device"):
      self.assertNotEqual(teacher.token_embedder.embedding.get_value().sharding.memory_kind, "pinned_host")
      self.assertFalse(teacher.token_embedder.parameter_memory_host_offload)

  def test_offload_unshared_params_real_decoder_pinned_host_forward_parity(self):
    """Real NNXDecoder with offloaded pinned_host params produces identical logits to device reference."""
    # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, MODEL_MODE_TRAIN
    from maxtext.layers.embeddings import Embed
    from maxtext.layers.nnx_decoders import NNXDecoder

    cfg = pyconfig.initialize(
        ["", get_test_config_path()],
        override_model_config=True,
        per_device_batch_size=1.0,
        run_name="offload_real_decoder_test",
        enable_checkpointing=False,
        base_num_decoder_layers=2,
        attention="dot_product",
        max_target_length=8,
        base_emb_dim=32,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        base_mlp_dim=64,
        head_dim=16,
        vocab_size=64,
        scan_layers=False,
        remat_policy="full",
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        skip_jax_distributed_system=True,
    )
    mesh = jax.sharding.Mesh(train_distill.maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    named = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def _build_pair():
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=jax.nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      return dec, emb

    teacher_dec, teacher_emb = nnx.jit(_build_pair)()
    student_dec, _ = nnx.jit(_build_pair)()
    for _, node in nnx.graph.iter_graph(teacher_dec):
      if isinstance(node, nnx.Param):
        node.set_value(jax.device_put(node.get_value(), named))

    ids = jax.random.randint(jax.random.PRNGKey(0), (1, cfg.max_target_length), 0, cfg.vocab_size)
    seg = jnp.full((1, cfg.max_target_length), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    pos = jnp.broadcast_to(jnp.arange(cfg.max_target_length)[None], (1, cfg.max_target_length))

    @nnx.jit
    def _fwd(dec, emb):
      return dec(emb, ids, pos, decoder_segment_ids=seg, deterministic=True, model_mode=MODEL_MODE_TRAIN)[0]

    ref_logits = np.asarray(_fwd(teacher_dec, teacher_emb))
    offloaded = lti_utils.offload_unshared_params(teacher_dec, student_dec)
    cfg.get_keys()["parameter_memory_host_offload"] = True
    offload_logits = np.asarray(_fwd(teacher_dec, teacher_emb))
    with self.subTest(name="offloaded_params"):
      self.assertGreater(offloaded, 0)
      self.assertEqual(teacher_dec.decoder_norm.scale.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="logits_parity"):
      np.testing.assert_allclose(offload_logits, ref_logits, rtol=1e-5, atol=1e-5)

  def test_offload_unshared_params_fused_lm_head_keeps_embedder_on_device_and_matches_forward(self):
    """Real pinned_host offload with `skip_submodules=('token_embedder',)` runs fused LM head cleanly."""
    # pylint: disable=import-outside-toplevel
    from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, MODEL_MODE_TRAIN
    from maxtext.layers.embeddings import Embed
    from maxtext.layers.nnx_decoders import NNXDecoder

    class _TeacherWrapper(nnx.Module):

      def __init__(self, token_embedder, decoder):
        self.token_embedder = token_embedder
        self.decoder = decoder

    cfg = pyconfig.initialize(
        ["", get_test_config_path()],
        override_model_config=True,
        per_device_batch_size=1.0,
        run_name="offload_fused_lm_head_test",
        enable_checkpointing=False,
        base_num_decoder_layers=2,
        attention="dot_product",
        max_target_length=8,
        base_emb_dim=32,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        base_mlp_dim=64,
        head_dim=16,
        vocab_size=64,
        logits_via_embedding=True,
        scan_layers=False,
        remat_policy="full",
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        skip_jax_distributed_system=True,
    )
    mesh = jax.sharding.Mesh(train_distill.maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    named = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def _build_model():
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=jax.nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      return _TeacherWrapper(emb, dec)

    teacher = nnx.jit(_build_model)()
    student = nnx.jit(_build_model)()
    for _, node in nnx.graph.iter_graph(teacher):
      if isinstance(node, nnx.Param):
        node.set_value(jax.device_put(node.get_value(), named))

    ids = jax.random.randint(jax.random.PRNGKey(0), (1, cfg.max_target_length), 0, cfg.vocab_size)
    seg = jnp.full((1, cfg.max_target_length), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    pos = jnp.broadcast_to(jnp.arange(cfg.max_target_length)[None], (1, cfg.max_target_length))

    @nnx.jit
    def _fused_forward(model):
      _, hidden, _ = model.decoder(
          model.token_embedder,
          ids,
          pos,
          decoder_segment_ids=seg,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      # Fused LM head multiplies hidden states directly against `token_embedder.embedding`.
      return jnp.einsum("bsd,vd->bsv", hidden, model.token_embedder.embedding.get_value())

    ref_logits = np.asarray(_fused_forward(teacher))
    offloaded = lti_utils.offload_unshared_params(teacher, student, skip_submodules=("token_embedder",))
    cfg.get_keys()["parameter_memory_host_offload"] = True
    offload_logits = np.asarray(_fused_forward(teacher))
    with self.subTest(name="decoder_offloaded"):
      self.assertGreater(offloaded, 0)
      self.assertEqual(teacher.decoder.decoder_norm.scale.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="embedder_kept_on_device"):
      self.assertNotEqual(teacher.token_embedder.embedding.get_value().sharding.memory_kind, "pinned_host")
    with self.subTest(name="fused_logits_parity"):
      np.testing.assert_allclose(offload_logits, ref_logits, rtol=1e-5, atol=1e-5)

  def test_train_distill_impl_wires_teacher_offload_and_effective_config(self):
    """_train_distill_impl validates teacher_model.config, passes skip_submodules, and flips both configs."""
    student_cfg = mock.Mock()
    student_cfg.mesh_axes = ("data",)
    student_cfg.logical_axis_rules = []
    student_cfg.load_parameters_path = "gs://student"
    student_cfg.student_params_to_update = []
    student_cfg.distill_weights_copy_map = {}
    student_cfg.distill_student_weights_share_map = {}
    student_cfg.distill_share_frozen_teacher_weights = False
    student_cfg.distill_offload_unshared_teacher_params = True
    student_cfg.distill_fused_lm_head = True
    student_cfg.distill_save_trainable_params_only = False
    student_cfg.distill_offline_grpo_advantages_path = ""
    student_cfg.steps = 1
    student_cfg.eval_interval = 0
    student_cfg.learn_to_init_mode = False
    student_cfg.save_checkpoint_on_completion = False
    student_cfg.enable_goodput_recording = False
    student_cfg.get_keys.return_value = {}

    teacher_keys = {}
    effective_keys = {}
    teacher_cfg = mock.Mock()
    teacher_cfg.load_parameters_path = "gs://teacher"
    teacher_cfg.get_keys.return_value = teacher_keys
    effective_teacher_cfg = SimpleNamespace(
        decoder_block="gemma4",
        scan_layers=True,
        param_scan_axis=0,
        num_decoder_layers=12,
        using_pipeline_parallelism=False,
        engram_layers=[],
        get_keys=lambda: effective_keys,
    )
    mock_teacher = mock.Mock()
    mock_teacher.config = effective_teacher_cfg
    mock_student = mock.Mock()
    mock_trainer = mock.Mock()
    mock_trainer._train_steps = 0
    mock_trainer.train_steps = 0
    mock_trainer.iter_steps = 0
    mock_trainer.with_gen_model_input_fn.return_value = mock_trainer

    with (
        mock.patch.object(train_distill.maxtext_utils, "create_device_mesh", return_value=np.array(jax.devices()[:1])),
        mock.patch.object(train_distill, "validate_config"),
        mock.patch.object(train_distill, "get_maxtext_model", side_effect=[mock_teacher, mock_student]),
        mock.patch.object(train_distill.lti_utils, "prepare_student_weights"),
        mock.patch.object(train_distill.quantizations, "apply_initial_weight_sparsity"),
        mock.patch.object(train_distill.lti_utils, "offload_unshared_params", return_value=4) as mock_offload,
        mock.patch.object(
            train_distill, "build_training_components", return_value=(mock.Mock(), mock.Mock(), mock.Mock())
        ),
        mock.patch.object(train_distill, "MaxTextDistillationTrainer", return_value=mock_trainer),
        mock.patch.object(
            train_distill.input_pipeline_interface, "create_data_iterator", return_value=(mock.Mock(), None)
        ),
    ):
      train_distill._train_distill_impl(student_cfg, teacher_cfg, is_offline=False)

    with self.subTest(name="offload_skips_token_embedder"):
      mock_offload.assert_called_once_with(mock_teacher, mock_student, skip_submodules=("token_embedder",))
    with self.subTest(name="effective_config_updated"):
      self.assertTrue(effective_keys.get("parameter_memory_host_offload"))
    with self.subTest(name="outer_teacher_config_updated"):
      self.assertTrue(teacher_keys.get("parameter_memory_host_offload"))

  def test_offload_unshared_params_warns_when_zero_offloaded(self):
    """Logs a warning if unshared teacher params existed but none had NamedSharding."""

    class _Plain(nnx.Module):

      def __init__(self):
        self.weight = nnx.Param(np.ones((2, 2), dtype=np.float32))

    teacher = _Plain()
    student = _Plain()
    with mock.patch.object(lti_utils.max_logging, "warning") as mock_warn:
      offloaded = lti_utils.offload_unshared_params(teacher, student)
    self.assertEqual(offloaded, 0)
    mock_warn.assert_called_once()


class DistillationConfigValidationTest(parameterized.TestCase):
  """Validators for the distillation memory/efficiency config fields."""

  def _init(self, *overrides):
    return pyconfig.initialize(["", get_test_config_path(), "skip_jax_distributed_system=True", *overrides])

  def test_fused_lm_head_requires_tied_embedding(self):
    with self.assertRaisesRegex(ValueError, "logits_via_embedding"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=False")

  def test_fused_lm_head_requires_divisible_chunks(self):
    with self.assertRaisesRegex(ValueError, "distill_lm_head_chunks"):
      self._init(
          "distill_fused_lm_head=True", "logits_via_embedding=True", "max_target_length=60", "distill_lm_head_chunks=8"
      )

  def test_fused_lm_head_rejects_parameter_host_offload(self):
    with self.assertRaisesRegex(ValueError, "parameter_memory_host_offload"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "parameter_memory_host_offload=True")

  def test_fused_lm_head_rejects_vocab_tiling(self):
    with self.assertRaisesRegex(ValueError, "num_vocab_tiling"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "num_vocab_tiling=2")

  def test_fused_lm_head_rejects_mtp_and_offline(self):
    with self.assertRaisesRegex(ValueError, "mtp_num_layers"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "mtp_num_layers=1")
    with self.assertRaisesRegex(ValueError, "offline_data_dir"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "offline_data_dir=/tmp/offline")

  def test_fused_lm_head_rejects_explicit_sharding_and_m3(self):
    with self.assertRaisesRegex(ValueError, "shard_mode='explicit'"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "shard_mode=explicit")
    with self.assertRaisesRegex(ValueError, "use_m3_model"):
      self._init("distill_fused_lm_head=True", "logits_via_embedding=True", "use_m3_model=True")

  def test_fused_lm_head_rl_config_validation(self):
    with self.assertRaisesRegex(ValueError, "logits_via_embedding"):
      config_types.RLConfig(
          run_name="rl_fused_test",
          model_name="qwen3-4b",
          distill_fused_lm_head=True,
          logits_via_embedding=False,
      )

  def test_fused_lm_head_valid_config(self):
    config = self._init(
        "distill_fused_lm_head=True", "logits_via_embedding=True", "max_target_length=64", "distill_lm_head_chunks=8"
    )
    self.assertTrue(config.distill_fused_lm_head)

  def test_save_trainable_params_only_requires_student_params_to_update(self):
    with self.assertRaisesRegex(ValueError, "student_params_to_update"):
      self._init("distill_save_trainable_params_only=True")
    with self.assertRaisesRegex(ValueError, "student_params_to_update"):
      config_types.RLConfig(
          run_name="rl_ckpt_test",
          model_name="qwen3-4b",
          distill_save_trainable_params_only=True,
      )

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_disables_trainable_only_ckpt_on_teacher_with_yaml_flag_and_cli_params(
      self, unused_mock_pathways, mock_train
  ):
    """YAML distill_save_trainable_params_only=True with CLI student_params_to_update passes teacher init."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "distill_save_trainable_params_only: true\n"
          "distill_skip_optimizer_checkpoint: true\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "student_params_to_update=['decoder/layers_0/']",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertTrue(student_cfg.distill_save_trainable_params_only)
      self.assertTrue(student_cfg.distill_skip_optimizer_checkpoint)
    with self.subTest(name="student_params"):
      self.assertEqual(student_cfg.student_params_to_update, ["decoder/layers_0/"])
    with self.subTest(name="teacher_disabled"):
      self.assertFalse(teacher_cfg.distill_save_trainable_params_only)
      self.assertFalse(teacher_cfg.distill_skip_optimizer_checkpoint)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_accepts_trainable_only_ckpt_with_student_overrides_params(self, unused_mock_pathways, mock_train):
    """CLI distill_save_trainable_params_only=True with student_overrides.student_params_to_update succeeds."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "student_overrides:\n"
          "  student_params_to_update: ['decoder/layers_0/']\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "distill_save_trainable_params_only=True",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertTrue(student_cfg.distill_save_trainable_params_only)
    with self.subTest(name="student_params"):
      self.assertEqual(student_cfg.student_params_to_update, ["decoder/layers_0/"])
    with self.subTest(name="teacher_disabled"):
      self.assertFalse(teacher_cfg.distill_save_trainable_params_only)

  def test_validate_config_rejects_trainable_only_ckpt_without_student_params(self):
    cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        distill_save_trainable_params_only=True,
        student_params_to_update=[],
        gradient_accumulation_steps=1,
        use_tunix_gradient_accumulation=True,
    )
    with self.assertRaisesRegex(ValueError, "student_params_to_update"):
      train_distill.validate_config(cfg, is_offline=False)

  def test_offload_unshared_teacher_params_requires_online(self):
    with self.assertRaisesRegex(ValueError, "distill_offload_unshared_teacher_params"):
      self._init("distill_offload_unshared_teacher_params=True", "offline_data_dir=/tmp/offline")

  def test_offload_unshared_teacher_params_enabled_online(self):
    cfg = self._init("distill_offload_unshared_teacher_params=True")
    self.assertTrue(cfg.distill_offload_unshared_teacher_params)

  def test_rl_config_rejects_offload_unshared_teacher_params_offline(self):
    with self.assertRaisesRegex(ValueError, "distill_offload_unshared_teacher_params"):
      config_types.RLConfig(
          run_name="test",
          model_name="qwen3-4b",
          distill_offload_unshared_teacher_params=True,
          offline_data_dir="/tmp/offline",
      )

  def test_validate_config_rejects_offload_unshared_teacher_params_offline(self):
    cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        distill_offload_unshared_teacher_params=True,
        offline_data_dir="",
        gradient_accumulation_steps=1,
        use_tunix_gradient_accumulation=True,
    )
    with self.assertRaisesRegex(ValueError, "distill_offload_unshared_teacher_params"):
      train_distill.validate_config(cfg, is_offline=True)

  @parameterized.named_parameters(
      ("pipeline_parallelism", {"using_pipeline_parallelism": True}, "using_pipeline_parallelism"),
      ("engram_layers", {"engram_layers": [2]}, "engram_layers"),
      ("mtp_num_layers", {"mtp_num_layers": 1}, "mtp_num_layers"),
      ("gemma4_small", {"decoder_block": "gemma4_small"}, "gemma4_small"),
      ("gpt3", {"decoder_block": "gpt3"}, "gpt3"),
      ("kimi_linear", {"decoder_block": "kimi_linear"}, "kimi_linear"),
      ("deepseek41", {"decoder_block": "deepseek41"}, "deepseek41"),
      ("deepseek4", {"decoder_block": "deepseek4"}, "deepseek4"),
      ("ming", {"decoder_block": "ming"}, "ming"),
      ("hy4", {"decoder_block": "hy4"}, "hy4"),
      ("muse_spark", {"decoder_block": "muse_spark"}, "muse_spark"),
      ("use_m3_model", {"use_m3_model": True}, "use_m3_model=True"),
      (
          "scanned_deepseek_batch_split_schedule",
          {"decoder_block": "deepseek", "scan_layers": True, "use_batch_split_schedule": True},
          "use_batch_split_schedule",
      ),
      (
          "scanned_nonzero_axis",
          {"decoder_block": "gemma4", "scan_layers": True, "param_scan_axis": 1},
          "param_scan_axis=0",
      ),
      (
          "scanned_gemma3_remainder",
          {"decoder_block": "gemma3", "scan_layers": True, "num_decoder_layers": 7},
          "remainder",
      ),
      (
          "scanned_gemma4_remainder",
          {"decoder_block": "gemma4", "scan_layers": True, "num_decoder_layers": 7},
          "remainder",
      ),
      (
          "scanned_qwen3_next_remainder",
          {
              "decoder_block": "qwen3_next",
              "scan_layers": True,
              "num_decoder_layers": 5,
              "inhomogeneous_layer_cycle_interval": 4,
          },
          "remainder",
      ),
  )
  def test_validate_config_rejects_unsupported_teacher_offload_layouts(self, teacher_overrides, expected_regex):
    student_cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        distill_offload_unshared_teacher_params=True,
        offline_data_dir="",
        gradient_accumulation_steps=1,
        use_tunix_gradient_accumulation=True,
    )
    teacher_defaults = {
        "context_parallel_load_balance": False,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
        "decoder_block": "gemma4",
        "scan_layers": False,
        "param_scan_axis": 0,
        "num_decoder_layers": 12,
        "using_pipeline_parallelism": False,
        "engram_layers": [],
    }
    teacher_cfg = SimpleNamespace(**{**teacher_defaults, **teacher_overrides})
    with self.assertRaisesRegex(ValueError, expected_regex):
      train_distill.validate_config(student_cfg, teacher_cfg, is_offline=False)

  def test_validate_config_allows_scanned_gemma4_divisible_layers(self):
    student_cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        distill_offload_unshared_teacher_params=True,
        offline_data_dir="",
        gradient_accumulation_steps=1,
        use_tunix_gradient_accumulation=True,
    )
    teacher_cfg = SimpleNamespace(
        context_parallel_load_balance=False,
        ici_context_parallelism=1,
        dcn_context_parallelism=1,
        context_sharding="context",
        decoder_block="gemma4",
        scan_layers=True,
        param_scan_axis=0,
        num_decoder_layers=30,
        using_pipeline_parallelism=False,
        engram_layers=[],
    )
    train_distill.validate_config(student_cfg, teacher_cfg, is_offline=False)

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_disables_offload_unshared_teacher_params_on_teacher(self, unused_mock_pathways, mock_train):
    """YAML distill_offload_unshared_teacher_params=True stays on student and is disabled on teacher."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "distill_offload_unshared_teacher_params: true\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(["train_distill.py", yml_path])
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertTrue(student_cfg.distill_offload_unshared_teacher_params)
    with self.subTest(name="teacher_disabled"):
      self.assertFalse(teacher_cfg.distill_offload_unshared_teacher_params)

  def test_distill_checkpoint_steps_rejects_negative_steps(self):
    with self.assertRaisesRegex(ValueError, "distill_checkpoint_steps"):
      self._init("distill_checkpoint_steps=[1,-5]")

  def test_rl_config_rejects_negative_distill_checkpoint_steps(self):
    with self.assertRaisesRegex(ValueError, "distill_checkpoint_steps"):
      config_types.RLConfig(
          run_name="test",
          model_name="qwen3-4b",
          distill_checkpoint_steps=[1, -5],
      )

  def test_distill_checkpoint_steps_builds_specific_steps_policy(self):
    student_cfg = self._init("distill_checkpoint_steps=[150,50,150,500]", "max_num_checkpoints_to_keep=5")
    teacher_cfg = self._init()
    with (
        mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)),
        mock.patch.object(train_distill, "get_distillation_optimizer", return_value=mock.Mock()),
    ):
      _, _, train_cfg = train_distill.build_training_components(student_cfg, teacher_cfg, is_offline=True)
    save_policy = train_cfg.checkpointing_options.save_decision_policy
    preserve_policy = train_cfg.checkpointing_options.preservation_policy
    with self.subTest(name="config_list"):
      self.assertEqual(student_cfg.distill_checkpoint_steps, [150, 50, 150, 500])
    with self.subTest(name="specific_steps_policy_type_and_steps"):
      self.assertIsInstance(save_policy, train_distill.ocp_v1.training.save_decision_policies.SpecificStepsPolicy)
      self.assertEqual(list(save_policy.steps), [50, 150, 500])
    with self.subTest(name="explicit_max_to_keep_policy"):
      self.assertIsInstance(preserve_policy, train_distill.ocp_v1.training.preservation_policies.LatestN)
      self.assertEqual(preserve_policy.n, 5)

  def test_distill_checkpoint_steps_default_max_to_keep_preserves_all(self):
    """Leaving max_num_checkpoints_to_keep=None preserves all step-selected checkpoints (>3)."""
    student_cfg = self._init("distill_checkpoint_steps=[10,20,30,40,50]")
    teacher_cfg = self._init()
    with (
        mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)),
        mock.patch.object(train_distill, "get_distillation_optimizer", return_value=mock.Mock()),
    ):
      _, _, train_cfg = train_distill.build_training_components(student_cfg, teacher_cfg, is_offline=True)
    save_policy = train_cfg.checkpointing_options.save_decision_policy
    with self.subTest(name="specific_steps"):
      self.assertIsInstance(save_policy, train_distill.ocp_v1.training.save_decision_policies.SpecificStepsPolicy)
      self.assertEqual(list(save_policy.steps), [10, 20, 30, 40, 50])
    with self.subTest(name="preserve_all_policy"):
      self.assertIsInstance(
          train_cfg.checkpointing_options.preservation_policy,
          train_distill.ocp_v1.training.preservation_policies.PreserveAll,
      )
    with self.subTest(name="max_to_keep_unset"):
      self.assertIsNone(train_cfg.checkpointing_options.max_to_keep)

  @parameterized.named_parameters(
      ("smaller_positive", 2),
      ("zero", 0),
  )
  def test_distill_checkpoint_steps_warns_when_max_to_keep_too_small(self, max_to_keep):
    student_cfg = self._init("distill_checkpoint_steps=[50,100,150]", f"max_num_checkpoints_to_keep={max_to_keep}")
    teacher_cfg = self._init()
    with (
        mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)),
        mock.patch.object(train_distill, "get_distillation_optimizer", return_value=mock.Mock()),
        mock.patch.object(train_distill.max_logging, "warning") as mock_warn,
    ):
      train_distill.build_training_components(student_cfg, teacher_cfg, is_offline=True)
    mock_warn.assert_called_once()

  def test_distill_donate_model_defaults_to_false(self):
    cfg = self._init()
    self.assertFalse(cfg.distill_donate_model)

  def test_should_save_final_checkpoint_skips_step_already_in_checkpoint_steps(self):
    cfg = SimpleNamespace(distill_checkpoint_steps=[50, 100], steps=100, checkpoint_period=30)
    self.assertFalse(train_distill._should_save_final_checkpoint(cfg, train_steps=100))  # pylint: disable=protected-access

  def test_should_save_final_checkpoint_saves_step_not_in_checkpoint_steps(self):
    cfg = SimpleNamespace(distill_checkpoint_steps=[50, 100], steps=100, checkpoint_period=100)
    self.assertTrue(train_distill._should_save_final_checkpoint(cfg, train_steps=75))  # pylint: disable=protected-access

  def test_should_save_final_checkpoint_uses_period_when_checkpoint_steps_empty(self):
    cfg = SimpleNamespace(distill_checkpoint_steps=[], steps=100, checkpoint_period=30)
    self.assertTrue(train_distill._should_save_final_checkpoint(cfg, train_steps=100))  # pylint: disable=protected-access

  def test_teacher_argv_forwards_runtime_infra_and_checkpointing_flags(self):
    argv = [
        "train_distill.py",
        "config.yml",
        "skip_jax_distributed_system=True",
        "jax_cache_dir=/tmp/cache",
        "base_output_directory=gs://out",
        "checkpoint_storage_concurrent_gb=32",
        "checkpoint_storage_use_ocdbt=True",
        "enable_goodput_recording=False",
        "monitor_goodput=False",
        "enable_checkpoint_cloud_logger=False",
        "log_config=False",
        "weight_sparsity_n=2",
        "distill_donate_model=True",
    ]
    forwarded = train_distill._teacher_argv(argv)  # pylint: disable=protected-access
    self.assertEqual(
        forwarded,
        [
            "train_distill.py",
            "config.yml",
            "skip_jax_distributed_system=True",
            "jax_cache_dir=/tmp/cache",
            "base_output_directory=gs://out",
            "checkpoint_storage_concurrent_gb=32",
            "checkpoint_storage_use_ocdbt=True",
            "enable_goodput_recording=False",
            "monitor_goodput=False",
            "enable_checkpoint_cloud_logger=False",
            "log_config=False",
        ],
    )

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_resets_student_only_distill_flags_on_teacher(self, unused_mock_pathways, mock_train):
    """YAML distill_checkpoint_steps/donate_model/skip_grad_norm stay on student and reset on teacher."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "distill_checkpoint_steps: [10, 20]\n"
          "distill_donate_model: true\n"
          "distill_skip_grad_norm: true\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(["train_distill.py", yml_path])
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertEqual(student_cfg.distill_checkpoint_steps, [10, 20])
      self.assertTrue(student_cfg.distill_donate_model)
      self.assertTrue(student_cfg.distill_skip_grad_norm)
    with self.subTest(name="teacher_reset"):
      self.assertEqual(teacher_cfg.distill_checkpoint_steps, [])
      self.assertFalse(teacher_cfg.distill_donate_model)
      self.assertFalse(teacher_cfg.distill_skip_grad_norm)

  def _make_mock_jit_trainer(self, donate_model: bool):
    """Constructs a minimal trainer stub for testing `jit_train_and_eval_step`."""
    # pylint: disable=no-value-for-parameter,protected-access
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.donate_model = donate_model
    trainer.maxtext_mesh = None
    trainer._jitted_train_step_fn = None
    trainer._jitted_eval_step_fn = None
    trainer.model = mock.Mock()
    trainer.optimizer = mock.Mock()
    trainer.grad_accumulator = mock.Mock()
    trainer.create_train_step_fn = mock.Mock(return_value=lambda *a, **kw: None)
    trainer.create_eval_step_fn = mock.Mock(return_value=lambda *a, **kw: None)
    return trainer

  def test_jit_train_and_eval_step_donates_model_when_enabled(self):
    trainer = self._make_mock_jit_trainer(donate_model=True)
    with mock.patch.object(nnx, "jit", side_effect=lambda fn, **kw: fn) as mock_jit:
      trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=False)
    self.assertEqual(mock_jit.call_args_list[0].kwargs["donate_argnames"], ("model", "optimizer", "grad_accumulator"))

  def test_jit_train_and_eval_step_defers_to_super_when_donate_disabled(self):
    trainer = self._make_mock_jit_trainer(donate_model=False)
    with mock.patch.object(
        train_distill.peft_trainer.PeftTrainer, "jit_train_and_eval_step", return_value=("t", "e")
    ) as mock_super:
      res = trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=False)
    with self.subTest(name="delegated"):
      mock_super.assert_called_once_with(skip_jit=False, cache_nnx_graph=False)
    with self.subTest(name="return_value"):
      self.assertEqual(res, ("t", "e"))

  def test_jit_train_step_with_donate_model_runs_two_real_steps(self):
    """Unmocked 2-step nnx.jit(..., donate_argnames=('model', 'optimizer', 'grad_accumulator')) updates student."""
    # pylint: disable=no-value-for-parameter,protected-access
    teacher = nnx.Linear(2, 2, rngs=nnx.Rngs(1))
    student = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    init_student_kernel = np.array(student.kernel.get_value(), copy=True)
    init_teacher_kernel = np.array(teacher.kernel.get_value(), copy=True)
    bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)
    opt = nnx.Optimizer(student, optax.sgd(0.1), wrt=nnx.Param)
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.donate_model = True
    trainer.skip_grad_norm = False
    trainer.wrt_filter = nnx.Param
    trainer._tunix_expects_grad_norm = True
    trainer.maxtext_mesh = None
    trainer._jitted_train_step_fn = None
    trainer._jitted_eval_step_fn = None
    trainer.model = bundle
    trainer.optimizer = opt
    trainer.grad_accumulator = None
    trainer.gen_model_input_fn = lambda x: x
    trainer.strategy = mock.Mock()
    trainer.strategy.student_forward_fn = lambda model, input_tokens, **kw: model(input_tokens)
    trainer.strategy.teacher_forward_fn = lambda model, input_tokens, **kw: model(input_tokens)
    trainer.strategy.create_labels = lambda targets, **kw: targets
    trainer.strategy.compute_loss = lambda s_out, t_out, labels, **kw: (jnp.sum((s_out - t_out) ** 2), {})
    trainer.create_train_step_fn = lambda: trainer._train_step
    trainer.create_eval_step_fn = lambda: lambda model, batch: (jnp.array(0.0), {})
    batch = {
        "input_tokens": jnp.ones((1, 2), dtype=jnp.float32),
        "positions": None,
        "targets": jnp.ones((1, 2), dtype=jnp.float32),
    }
    jitted_train, _ = trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=False)
    loss_1, _, _ = jitted_train(batch)
    loss_2, _, _ = jitted_train(batch)
    with self.subTest(name="loss_decreased"):
      self.assertLess(float(loss_2), float(loss_1))
    with self.subTest(name="student_updated"):
      self.assertFalse(np.allclose(np.asarray(student.kernel.get_value()), init_student_kernel))
    with self.subTest(name="teacher_unchanged"):
      np.testing.assert_array_equal(np.asarray(teacher.kernel.get_value()), init_teacher_kernel)

  def test_jit_train_step_with_donate_model_cached_graph_shared_params_and_eval(self):
    """Unmocked 2-step donate_model with `cache_nnx_graph=True`, shared frozen params, and interleaved eval."""
    # pylint: disable=no-value-for-parameter,protected-access

    class _TwoLayer(nnx.Module):

      def __init__(self, seed):
        self.frozen = nnx.Linear(2, 2, rngs=nnx.Rngs(seed))
        self.trainable = nnx.Linear(2, 2, rngs=nnx.Rngs(seed + 1))

      def __call__(self, x):
        return self.trainable(self.frozen(x))

    teacher = _TwoLayer(0)
    student = _TwoLayer(0)
    student.trainable.kernel.set_value(student.trainable.kernel.get_value() + 1.0)
    shared_count = lti_utils.share_frozen_params(student, teacher, lambda path: path[0] == "frozen")
    init_frozen = np.array(teacher.frozen.kernel.get_value(), copy=True)
    init_student_trainable = np.array(student.trainable.kernel.get_value(), copy=True)
    init_teacher_trainable = np.array(teacher.trainable.kernel.get_value(), copy=True)

    def _trainable_filter(path, val):
      return isinstance(val, nnx.Param) and path[0] == "trainable"

    bundle = train_distill.ModelBundle(teacher_model=teacher, student_model=student)
    opt = nnx.Optimizer(student, optax.sgd(0.1), wrt=_trainable_filter)
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.donate_model = True
    trainer.skip_grad_norm = False
    trainer.wrt_filter = _trainable_filter
    trainer._tunix_expects_grad_norm = True
    trainer.maxtext_mesh = None
    trainer._jitted_train_step_fn = None
    trainer._jitted_eval_step_fn = None
    trainer.model = bundle
    trainer.optimizer = opt
    trainer.grad_accumulator = None
    trainer.gen_model_input_fn = lambda x: x
    trainer.strategy = mock.Mock()
    trainer.strategy.student_forward_fn = lambda model, input_tokens, **kw: model(input_tokens)
    trainer.strategy.teacher_forward_fn = lambda model, input_tokens, **kw: model(input_tokens)
    trainer.strategy.create_labels = lambda targets, **kw: targets
    trainer.strategy.compute_loss = lambda s_out, t_out, labels, **kw: (jnp.sum((s_out - t_out) ** 2), {})
    trainer.strategy.compute_eval_loss = lambda s_out, labels: (jnp.sum((s_out - labels) ** 2), {})
    trainer.create_train_step_fn = lambda: trainer._train_step
    trainer.create_eval_step_fn = lambda: trainer._eval_step
    input_tokens = jnp.ones((1, 2), dtype=jnp.float32)
    batch = {
        "input_tokens": input_tokens,
        "positions": None,
        "targets": jnp.asarray(teacher(input_tokens)),
    }
    jitted_train, jitted_eval = trainer.jit_train_and_eval_step(skip_jit=False, cache_nnx_graph=True)
    loss_1, _, _ = jitted_train(batch)
    eval_1, _ = jitted_eval(batch)
    loss_2, _, _ = jitted_train(batch)
    eval_2, _ = jitted_eval(batch)
    with self.subTest(name="shared_frozen_params"):
      self.assertGreater(shared_count, 0)
      self.assertIs(student.frozen.kernel, teacher.frozen.kernel)
    with self.subTest(name="losses_decrease_across_interleaved_eval"):
      self.assertLess(float(loss_2), float(loss_1))
      self.assertLess(float(eval_2), float(eval_1))
    with self.subTest(name="trainable_updated_and_frozen_preserved"):
      self.assertFalse(np.allclose(np.asarray(student.trainable.kernel.get_value()), init_student_trainable))
      np.testing.assert_array_equal(np.asarray(teacher.trainable.kernel.get_value()), init_teacher_trainable)
      np.testing.assert_array_equal(np.asarray(teacher.frozen.kernel.get_value()), init_frozen)

  def _make_train_step_fixture(self, skip_grad_norm: bool):
    """Builds a minimal offline `_train_step` fixture for testing `distill_skip_grad_norm`."""
    # pylint: disable=no-value-for-parameter,protected-access
    student = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    bundle = train_distill.ModelBundle(teacher_model=None, student_model=student)
    opt = nnx.Optimizer(student, optax.sgd(0.1), wrt=nnx.Param)
    trainer = train_distill.MaxTextDistillationTrainer.__new__(train_distill.MaxTextDistillationTrainer)
    trainer.wrt_filter = nnx.Param
    trainer._tunix_expects_grad_norm = True
    trainer.skip_grad_norm = skip_grad_norm
    trainer.gen_model_input_fn = lambda x: x
    trainer.strategy = mock.Mock()
    trainer.strategy.student_forward_fn = lambda model, input_tokens, **kw: model(input_tokens)
    trainer.strategy.create_labels = lambda targets, **kw: targets
    trainer.strategy.compute_loss = lambda s_out, t_out, labels, **kw: (jnp.sum(s_out**2), {})
    batch = {
        "input_tokens": jnp.ones((1, 2), dtype=jnp.float32),
        "positions": None,
        "targets": jnp.ones((1, 2), dtype=jnp.float32),
        "teacher_output": jnp.zeros((1, 2), dtype=jnp.float32),
    }
    return trainer, bundle, opt, batch

  def test_train_step_skip_grad_norm_true_returns_zero(self):
    trainer, bundle, opt, batch = self._make_train_step_fixture(skip_grad_norm=True)
    with mock.patch.object(optax, "global_norm", wraps=optax.global_norm) as mock_gn:
      _, _, grad_norm = trainer._train_step(bundle, opt, None, batch)  # pylint: disable=protected-access
    with self.subTest(name="global_norm_not_called"):
      mock_gn.assert_not_called()
    with self.subTest(name="grad_norm_zero"):
      self.assertEqual(float(grad_norm), 0.0)

  def test_train_step_skip_grad_norm_false_computes_norm(self):
    trainer, bundle, opt, batch = self._make_train_step_fixture(skip_grad_norm=False)
    with mock.patch.object(optax, "global_norm", wraps=optax.global_norm) as mock_gn:
      _, _, grad_norm = trainer._train_step(bundle, opt, None, batch)  # pylint: disable=protected-access
    with self.subTest(name="global_norm_called"):
      mock_gn.assert_called_once()
    with self.subTest(name="grad_norm_positive"):
      self.assertGreater(float(grad_norm), 0.0)

  def test_train_distill_forwards_grpo_shaping_config_to_strategy(self):
    """Verifies build_training_components plumbs GRPO shaping fields into CombinedDistillationStrategy."""
    student_cfg = self._init(
        "distill_grpo_pos_only_kl=False",
        "distill_grpo_seq_norm=False",
        "distill_grpo_neg_tail_tokens=64",
        "distill_grpo_stop_token_ids=[2,99]",
    )
    teacher_cfg = self._init()
    with (
        mock.patch.object(train_distill.tokenizer, "build_tokenizer", return_value=mock.Mock(pad_id=0)),
        mock.patch.object(train_distill, "get_distillation_optimizer", return_value=mock.Mock()),
    ):
      strategy, _, _ = train_distill.build_training_components(student_cfg, teacher_cfg, is_offline=True)
    self.assertFalse(strategy.grpo_pos_only_kl)
    self.assertFalse(strategy.grpo_seq_norm)
    self.assertEqual(strategy.grpo_neg_tail_tokens, 64)
    self.assertEqual(strategy.grpo_stop_token_ids, (2, 99))

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_disables_offline_grpo_on_teacher_with_yaml_path_and_cli_flags(self, unused_mock_pathways, mock_train):
    """YAML distill_offline_grpo_advantages_path with CLI packing/shuffling=False passes teacher init."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "distill_offline_grpo_advantages_path: gs://bucket/adv.npy\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "packing=False",
              "enable_data_shuffling=False",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertEqual(student_cfg.distill_offline_grpo_advantages_path, "gs://bucket/adv.npy")
    with self.subTest(name="teacher_disabled"):
      self.assertEqual(teacher_cfg.distill_offline_grpo_advantages_path, "")

  @mock.patch.object(train_distill, "train_distill")
  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  def test_main_accepts_offline_grpo_with_student_overrides_packing_and_shuffling(self, unused_mock_pathways, mock_train):
    """CLI distill_offline_grpo_advantages_path with student_overrides packing/shuffling=False succeeds."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as tmp:
      tmp.write(
          f"base_config: {get_test_config_path()}\n"
          "skip_jax_distributed_system: true\n"
          "student_overrides:\n"
          "  packing: false\n"
          "  enable_data_shuffling: false\n"
          "teacher_overrides:\n"
          "  load_parameters_path: gs://teacher\n"
      )
      yml_path = tmp.name
    try:
      train_distill.main(
          [
              "train_distill.py",
              yml_path,
              "distill_offline_grpo_advantages_path=gs://bucket/adv.npy",
          ]
      )
    finally:
      os.unlink(yml_path)
    student_cfg, teacher_cfg, _, _ = mock_train.call_args.args
    with self.subTest(name="student_enabled"):
      self.assertEqual(student_cfg.distill_offline_grpo_advantages_path, "gs://bucket/adv.npy")
      self.assertFalse(student_cfg.packing)
      self.assertFalse(student_cfg.enable_data_shuffling)
    with self.subTest(name="teacher_disabled"):
      self.assertEqual(teacher_cfg.distill_offline_grpo_advantages_path, "")

  def test_validate_config_rejects_invalid_offline_grpo_settings(self):
    base = {
        "context_parallel_load_balance": False,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
        "distill_offline_grpo_advantages_path": "gs://bucket/adv.npy",
        "offline_data_dir": "",
        "packing": False,
        "enable_data_shuffling": False,
        "gradient_accumulation_steps": 1,
        "use_tunix_gradient_accumulation": True,
    }
    with self.subTest(name="offline_mode"):
      with self.assertRaisesRegex(ValueError, "offline_data_dir"):
        train_distill.validate_config(SimpleNamespace(**base), is_offline=True)
    with self.subTest(name="packing_true"):
      with self.assertRaisesRegex(ValueError, "packing=False"):
        train_distill.validate_config(SimpleNamespace(**{**base, "packing": True}), is_offline=False)
    with self.subTest(name="shuffling_true"):
      with self.assertRaisesRegex(ValueError, "enable_data_shuffling=False"):
        train_distill.validate_config(SimpleNamespace(**{**base, "enable_data_shuffling": True}), is_offline=False)
    with self.subTest(name="multihost_synthetic_rejected"):
      with mock.patch.object(jax, "process_count", return_value=2):
        with self.assertRaisesRegex(ValueError, "dataset_type='synthetic'"):
          train_distill.validate_config(SimpleNamespace(**{**base, "dataset_type": "synthetic"}), is_offline=False)
    with self.subTest(name="singlehost_synthetic_allowed"):
      with mock.patch.object(jax, "process_count", return_value=1):
        train_distill.validate_config(SimpleNamespace(**{**base, "dataset_type": "synthetic"}), is_offline=False)

  def test_validate_config_rejects_packed_student_with_unpacked_teacher(self):
    """validate_config rejects packed online students paired with an unpacked teacher."""
    base = {
        "context_parallel_load_balance": False,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
        "gradient_accumulation_steps": 1,
        "use_tunix_gradient_accumulation": True,
    }
    unpacked_teacher = SimpleNamespace(**base, packing=False)
    packed_teacher = SimpleNamespace(**base, packing=True)
    packed_cases = [("explicit_packing", SimpleNamespace(**base, packing=True))]
    for file_type in ("mmap", "mmap_npy"):
      mmap_student = SimpleNamespace(
          **base,
          packing=False,
          dataset_type="grain",
          grain_file_type=file_type,
          reset_attention_mask=True,
      )
      packed_cases.append((f"grain_{file_type}", mmap_student))
    for name, student in packed_cases:
      with self.subTest(name=f"reject_{name}"):
        with self.assertRaisesRegex(ValueError, "packed student batches into a teacher with packing=False"):
          train_distill.validate_config(student, unpacked_teacher, is_offline=False)
      with self.subTest(name=f"allow_offline_{name}"):
        train_distill.validate_config(student, unpacked_teacher, is_offline=True)
      with self.subTest(name=f"allow_packed_teacher_{name}"):
        train_distill.validate_config(student, packed_teacher, is_offline=False)
    mmap_no_reset = SimpleNamespace(
        **base,
        packing=False,
        dataset_type="grain",
        grain_file_type="mmap",
        reset_attention_mask=False,
    )
    train_distill.validate_config(mmap_no_reset, unpacked_teacher, is_offline=False)
    train_distill.validate_config(SimpleNamespace(**base, packing=False), packed_teacher, is_offline=False)


class TrainDistillGradientAccumulationTest(parameterized.TestCase):
  """Regression tests for Tunix gradient accumulation in `train_distill` and `distillation*.yml`."""

  @parameterized.parameters(
      "distillation.yml",
      "distillation-sft.yml",
      "distillation-qwen3.yml",
      "distillation_gpt_oss_20b.yml",
      "distillation_qwen3_30b_base.yml",
      "distillation_qwen3_30b_base_pdbs8.yml",
  )
  def test_distillation_configs_enable_tunix_gradient_accumulation(self, config_name):
    cfg = pyconfig.initialize(
        ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", config_name), "skip_jax_distributed_system=True"]
    )
    self.assertTrue(cfg.use_tunix_gradient_accumulation)

  def test_validate_config_rejects_ga_without_tunix_ga(self):
    base = {
        "context_parallel_load_balance": False,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
    }
    with self.assertRaisesRegex(ValueError, "use_tunix_gradient_accumulation=True"):
      train_distill.validate_config(
          SimpleNamespace(**base, gradient_accumulation_steps=2, use_tunix_gradient_accumulation=False),
          is_offline=True,
      )
    train_distill.validate_config(
        SimpleNamespace(**base, gradient_accumulation_steps=2, use_tunix_gradient_accumulation=True),
        is_offline=True,
    )
    train_distill.validate_config(
        SimpleNamespace(**base, gradient_accumulation_steps=1, use_tunix_gradient_accumulation=False),
        is_offline=True,
    )

  @mock.patch.object(train_distill.pathwaysutils, "initialize")
  @mock.patch.object(pyconfig, "initialize")
  def test_main_rejects_mismatched_use_tunix_gradient_accumulation(self, mock_pyconfig_init, unused_mock_pathways):
    """main() rejects mismatched use_tunix_gradient_accumulation between student and teacher."""
    mock_global = mock.Mock(
        student_overrides={},
        teacher_overrides={"load_parameters_path": "gs://teacher"},
        offline_data_dir=None,
        base_output_directory="",
        run_name="",
        distill_beta=0.0,
        distill_layer_indices=None,
        distill_fused_lm_head=False,
        distill_lm_head_chunks=8,
    )
    shared = {"per_device_batch_size": 2, "max_target_length": 64, "gradient_accumulation_steps": 2, "distill_beta": 0.0}
    mock_student_cfg = mock.Mock(**shared, distill_fused_lm_head=False, use_tunix_gradient_accumulation=True)
    mock_teacher_cfg = mock.Mock(**shared, distill_fused_lm_head=False, use_tunix_gradient_accumulation=False)
    mock_pyconfig_init.side_effect = [mock_global, mock_student_cfg, mock_teacher_cfg]

    with self.assertRaisesRegex(ValueError, "use_tunix_gradient_accumulation"):
      train_distill.main(["train_distill.py", "config.yml"])

  @parameterized.named_parameters(
      ("hf", "hf", "hf"),
      ("grain_hf", "grain", "hf"),
  )
  def test_train_distill_gradient_accumulation_microbatch_and_step_counts(self, dataset_type, grain_file_type):
    num_devices = jax.device_count()
    ga_steps = 2
    train_steps = 2
    num_rows = max(64, num_devices * 16)
    rows_per_fwd = []

    orig_prepare = train_distill.MaxTextDistillationTrainer._prepare_inputs
    orig_train_distill = train_distill.train_distill

    def spy_prepare(trainer_self, input_data):
      rows_per_fwd.append(int(input_data.input_tokens.shape[0]))
      return orig_prepare(trainer_self, input_data)

    def random_teacher(student_cfg, teacher_cfg, *args, **kwargs):
      teacher_cfg.get_keys()["load_parameters_path"] = ""
      return orig_train_distill(student_cfg, teacher_cfg, *args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp_dir:
      text_path = os.path.join(tmp_dir, "text.jsonl")
      with open(text_path, "w", encoding="utf-8") as f:
        for i in range(num_rows):
          f.write(json.dumps({"text": f"sample {i} " + "lorem ipsum dolor sit amet " * 3}) + "\n")

      tiny = [
          "base_emb_dim=32",
          "base_num_query_heads=2",
          "base_num_kv_heads=2",
          "base_mlp_dim=64",
          "base_num_decoder_layers=2",
          "head_dim=16",
      ]
      argv = [
          "",
          os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "distillation.yml"),
          f"base_output_directory={tmp_dir}",
          "run_name=kd_ga_e2e",
          f"tokenizer_path={os.path.join(MAXTEXT_ASSETS_ROOT, 'tokenizers', 'qwen3-tokenizer')}",
          "tokenizer_type=huggingface",
          f"dataset_type={dataset_type}",
          f"grain_file_type={grain_file_type}",
          "hf_path=json",
          f"hf_train_files={text_path}",
          "train_split=train",
          "enable_data_shuffling=False",
          "student_overrides.model_name=default",
          "teacher_overrides.model_name=default",
          "teacher_overrides.load_parameters_path=/unused",
          "vocab_size=151936",
          "teacher_overrides.vocab_size=151936",
          "packing=false",
          "max_target_length=16",
          "add_bos=False",
          "add_eos=False",
          "per_device_batch_size=1",
          f"gradient_accumulation_steps={ga_steps}",
          f"steps={train_steps}",
          "enable_checkpointing=False",
          "attention=dot_product",
          "scan_layers=False",
          "eval_interval=0",
          "enable_goodput_recording=False",
          "monitor_goodput=False",
          "skip_jax_distributed_system=True",
          "grain_worker_count=0",
          *tiny,
          *[f"teacher_overrides.{t}" for t in tiny],
      ]
      with (
          mock.patch.object(
              train_distill.MaxTextDistillationTrainer, "_prepare_inputs", autospec=True, side_effect=spy_prepare
          ),
          mock.patch.object(train_distill, "train_distill", side_effect=random_teacher),
      ):
        train_distill.main(argv)

    expected_micro = num_devices
    expected_step = expected_micro * ga_steps
    self.assertEqual(rows_per_fwd, [expected_micro] * (train_steps * ga_steps))
    per_step = [sum(rows_per_fwd[i : i + ga_steps]) for i in range(0, len(rows_per_fwd), ga_steps)]
    self.assertEqual(per_step, [expected_step] * train_steps)


if __name__ == "__main__":
  absltest.main()
