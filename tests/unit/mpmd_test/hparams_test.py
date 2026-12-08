# Copyright 2026 Google LLC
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

"""Tests for the MPMD pipeline's hyperparameters and their flags (no JAX)."""

import dataclasses
import os
import re
import tempfile
import unittest
from unittest import mock

from absl import flags
import pytest

from maxtext.experimental.mpmd.partir import hparams as hp

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_hparams_test")


def parse(argv):
  """Parses `argv` with the hyperparameter flags registered on a fresh FlagValues."""
  flag_values = flags.FlagValues()
  hp.define_flags(flag_values)
  flag_values(["prog", *argv])
  return flag_values


class ScheduleTest(unittest.TestCase):

  def test_aliases_and_oss_spellings(self):
    for raw, want in [
        ("1F1B", "ONE_FWD_ONE_BWD"),
        ("gpipe", "GPIPE"),
        ("GPipe", "GPIPE"),
        ("ZB-H1", "ZERO_BUBBLE_H1"),
        ("ZeroBubbleH1", "ZERO_BUBBLE_H1"),
        ("ZeroBubbleH2HalfTxLatency", "ZERO_BUBBLE_H2_HALF_TX_LATENCY"),
        ("GPipeBut1F1BForLastMesh", "GPIPE_BUT_1F1B_FOR_LAST_MESH"),
        ("Circular", "CIRCULAR"),
        ("None", "NONE"),
    ]:
      self.assertEqual(hp.normalize_schedule(raw), want, raw)
    with self.assertRaisesRegex(ValueError, "Unknown pipeline schedule"):
      hp.normalize_schedule("2F2B")

  def test_schedule_help_lists_only_usable_schedules(self):
    text = parse([])["pipeline_schedule"].help
    self.assertIn("ONE_FWD_ONE_BWD", text)
    for name in hp.UNSUPPORTED_SCHEDULES:
      self.assertNotIn(f"{name},", text)
      self.assertNotIn(f"{name} (", text)

  def test_every_schedule_has_an_oss_name(self):
    self.assertEqual(set(hp.OSS_SCHEDULE_NAMES), set(hp.PIPELINE_SCHEDULES))
    # The OSS spellings round-trip through normalize_schedule.
    for name, oss in hp.OSS_SCHEDULE_NAMES.items():
      self.assertEqual(hp.normalize_schedule(oss), name)


class HparamsTest(unittest.TestCase):

  def test_validation(self):
    with self.assertRaisesRegex(ValueError, "divisible by num_stages"):
      hp.Hparams(num_layers=6, num_stages=4)
    with self.assertRaisesRegex(ValueError, "must have length"):
      hp.Hparams(num_layers=8, num_stages=4, stage_layer_counts="1,2,3")
    with self.assertRaisesRegex(ValueError, "must equal"):
      hp.Hparams(num_layers=8, num_stages=2, stage_layer_counts="3,4")
    self.assertEqual(hp.Hparams(num_layers=8, num_stages=2, stage_layer_counts="3,5").stage_layer_counts, (3, 5))
    with self.assertRaisesRegex(ValueError, "moe_dispatch"):
      hp.Hparams(expert=2, moe_dispatch="all_to_all")
    for bad in ("dtype", "=float32", " dtype=float32"):
      with self.assertRaisesRegex(ValueError, "key=value"):
        hp.Hparams(maxtext_overrides=(bad,))
    self.assertEqual(hp.Hparams(maxtext_overrides="dtype=float32").maxtext_overrides, ("dtype=float32",))
    # A MaxText key a hyperparameter owns must be set through that flag.
    for owned, flag in (
        ("learning_rate=1e-5", "--learning_rate"),
        ("per_device_batch_size=4", "--per_device_batch_size"),
        ("ici_fsdp_parallelism=2", "--fsdp"),
        ("scan_layers=true", "one computation per layer"),
        ("remat_policy=full", "--remat and --remat_policy"),
    ):
      with self.assertRaisesRegex(ValueError, flag):
        hp.Hparams(maxtext_overrides=(owned,))
    with self.assertRaisesRegex(ValueError, "--num_microbatches"):
      hp.Hparams(maxtext_overrides=("gradient_accumulation_steps=4",))
    with self.assertRaisesRegex(ValueError, "YaRN"):
      hp.Hparams(model_name="deepseek3-tiny", maxtext_overrides=("rope_type=yarn",))
    self.assertEqual(
        hp.Hparams(model_name="simple", maxtext_overrides=("rope_type=llama3.1",)).maxtext_overrides,
        ("rope_type=llama3.1",),
    )
    for schedule in ("ParallelPipelinesWithWrapAround", "Circular", "CIRCULAR_WITH_REVERSED_BACKWARD"):
      with self.assertRaisesRegex(ValueError, "not supported"):
        hp.Hparams(pipeline_schedule=schedule)

  def test_only_the_supported_decoder_blocks(self):
    for model_name, block in (
        ("simple", "simple_mlp"),
        ("deepseek3-tiny", "deepseek"),
        ("llama3.1-8b", "llama2"),
        ("mistral-7b", "mistral"),
        ("mixtral-8x7b", "mixtral"),
        ("qwen3-0.6b", "qwen3"),
        ("qwen3-30b-a3b", "qwen3_moe"),
    ):
      self.assertEqual(hp.Hparams(model_name=model_name).decoder_block, block)
    for model_name, block in (("gpt3-52k", "gpt3"), ("deepseek4-tiny", "deepseek4"), ("gemma4-e2b", "gemma4_small")):
      with self.assertRaisesRegex(ValueError, f"decoder_block={block}, which the MPMD pipeline does not build"):
        hp.Hparams(model_name=model_name)

  def test_a_model_config_without_a_decoder_block_is_refused(self):
    """A model config that names no decoder block is refused; it was once built as the toy simple_mlp block under the
    model's name.  The m3-only models (MaxText's m3 backend: a registry preset, no config, no decoder block) have no
    config to read: refused as missing, naming the m3 backend."""
    with tempfile.TemporaryDirectory() as configs:
      os.makedirs(os.path.join(configs, "models"))
      with open(os.path.join(configs, "models", "no-block.yml"), "w", encoding="utf-8") as f:
        f.write("base_emb_dim: 64\n")
      hp.read_model_yaml_metadata.cache_clear()
      self.addCleanup(hp.read_model_yaml_metadata.cache_clear)
      with mock.patch.object(hp, "MAXTEXT_CONFIGS_DIR", configs):
        with self.assertRaisesRegex(ValueError, "model_name=no-block: its MaxText config names no decoder_block"):
          hp.infer_decoder_block("no-block")
    for model_name in ("granite-3.0-1b-a400m", "glm5.3-flash"):
      with self.assertRaisesRegex(FileNotFoundError, f"model_name='{model_name}'.*m3-only model"):
        hp.Hparams(model_name=model_name, maxtext_overrides=("logits_via_embedding=false", "mhc_expansion_rate=1"))

  def test_a_deprecated_model_config_is_read(self):
    """pyconfig loads a model whose config moved to configs/models/deprecated/ (with a warning), and so does this."""
    self.assertTrue(hp.model_config_path("mistral-7b").endswith(os.path.join("models", "deprecated", "mistral-7b.yml")))
    self.assertEqual(hp.infer_decoder_block("mixtral-8x7b"), "mixtral")
    self.assertTrue(hp.model_config_path("llama3.1-8b").endswith(os.path.join("models", "llama3.1-8b.yml")))
    self.assertIsNone(hp.model_config_path("llama3.1-8b-does-not-exist"))

  def test_a_missing_model_config_is_refused(self):
    """pyconfig would go on with base.yml's model under the name; the launcher refuses it before any slice is up."""
    for overrides in ((), ("rope_type=yarn",)):  # the override check reads the model config too
      with self.assertRaisesRegex(FileNotFoundError, "would silently fall back"):
        hp.Hparams(model_name="llama3.1-8b-does-not-exist", maxtext_overrides=overrides)

  def test_remat_policies(self):
    """MaxText's resolver takes each (models_test checks it); any other name fails before a model is built."""
    for policy in hp.REMAT_POLICIES:
      self.assertEqual(hp.Hparams(remat=True, remat_policy=policy).mpmd_remat_policy, policy)
    # MaxText's offloading and quantization policies, names only the MPMD model knew, none, and a typo.
    for policy in ("qkv_proj_offloaded", "custom", "minimal_with_quantization", "alternate", "dots", "none", "minimum"):
      with self.assertRaisesRegex(ValueError, f"remat_policy={policy} is not one the MPMD model checkpoints"):
        hp.Hparams(remat=True, remat_policy=policy)

  def test_job_args_cover_every_field(self):
    """The launcher can forward every hyperparameter."""
    fields = {f.name for f in dataclasses.fields(hp.Hparams)}
    self.assertEqual(fields, set(hp.FORWARDED_FLAGS))

  def test_job_args_round_trip(self):
    want = hp.Hparams(
        model_name="deepseek3-tiny",
        num_layers=12,
        num_stages=3,
        fsdp=2,
        num_microbatches=6,
        pipeline_schedule="ZB-H1",
        remat=True,
        stage_layer_counts="3,4,5",
        per_device_batch_size=1.5,
        maxtext_overrides=("dtype=float32", "attention=dot_product"),
    )
    self.assertEqual(hp.from_flags(parse(hp.job_argv(hp.to_job_args(want)))), want)

  def test_flags_are_defined_once_where_asked(self):
    flag_values = flags.FlagValues()
    hp.define_flags(flag_values)
    hp.define_flags(flag_values)  # a second call is a no-op
    self.assertIn("num_microbatches", flag_values)

  def test_real_models_keep_their_dimensions_unless_given(self):
    self.assertEqual(hp.from_flags(parse(["--model_name=llama3.1-8b"])).emb_dim, -1)
    self.assertEqual(hp.from_flags(parse(["--model_name=llama3.1-8b", "--emb_dim=256"])).emb_dim, 256)
    self.assertEqual(hp.from_flags(parse(["--model_name=simple"])).emb_dim, hp.Hparams().emb_dim)
    self.assertEqual(hp.from_flags(parse(["--pp=2", "--num_layers=4"])).num_stages, 2)

  def test_float32_gmm_tiles(self):
    self.assertEqual(hp.float32_gmm_tiles(hp.Hparams()), {})
    tiles = hp.float32_gmm_tiles(hp.Hparams(maxtext_overrides=("dtype=float32",)))
    self.assertEqual(len(tiles), 12)
    self.assertEqual(set(tiles.values()), {512})
    self.assertEqual(hp.float32_gmm_tiles(hp.Hparams(maxtext_overrides=("dtype=float32", "dtype=bfloat16"))), {})
    self.assertEqual(hp.override_value(hp.Hparams(maxtext_overrides=("a=1", "b=2", "a=3")), "a"), "3")

  def test_moe_dispatch_overrides(self):
    self.assertEqual(hp.moe_dispatch_overrides(hp.Hparams()), {})
    ring = hp.moe_dispatch_overrides(hp.Hparams(expert=4, moe_dispatch="ring_of_experts"))
    self.assertTrue(ring["use_ring_of_experts"])
    self.assertEqual(ring["ici_expert_parallelism"], 4)
    self.assertEqual(
        set(ring), {"ici_expert_parallelism", "use_ring_of_experts", "use_ragged_sort", "num_moe_token_chunks"}
    )

  def test_microbatch_split(self):
    h = hp.Hparams(num_microbatches=4, per_device_batch_size=2.0)
    hp.check_microbatch_split(h, devices_per_stage=4, data_parallel_size=2)  # 8 rows, microbatches of 2 over 2
    with self.assertRaisesRegex(ValueError, "2 sequences per microbatch, which must be a multiple of the 4 devices"):
      hp.check_microbatch_split(h, devices_per_stage=4, data_parallel_size=4)
    with self.assertRaisesRegex(ValueError, "Global batch 6"):
      hp.check_microbatch_split(h, devices_per_stage=3, data_parallel_size=1)  # 6 rows in 4 microbatches
    with self.assertRaisesRegex(ValueError, r"Global batch 0 \(per_device_batch_size 0.25 x 2 devices per stage\)"):
      hp.check_microbatch_split(hp.Hparams(per_device_batch_size=0.25), devices_per_stage=2, data_parallel_size=1)

  def test_microbatch_split_on_the_devices(self):
    """The devices split into stages as mesh_utils.create_stage_meshes splits them, or the check says why not."""
    h = hp.Hparams(num_stages=2, num_microbatches=2, per_device_batch_size=2.0)
    hp.check_microbatch_split_on(h, 8)  # 4 devices a stage, fsdp 4: 8 rows in microbatches of 4
    for devices in (0, 1, 7):  # fewer devices than stages gave a stage 0 rows, which every split check passed
      with self.assertRaisesRegex(ValueError, f"^{devices} devices do not split into 2 stages"):
        hp.check_microbatch_split_on(h, devices)
    with self.assertRaisesRegex(ValueError, "A stage's 3 devices .* do not split over expert=2"):
      hp.check_microbatch_split_on(dataclasses.replace(h, expert=2), 6)
    with self.assertRaisesRegex(ValueError, "2 sequences per microbatch, which must be a multiple of the 4 devices"):
      hp.check_microbatch_split_on(dataclasses.replace(h, per_device_batch_size=1.0), 8)

  def test_ragged_buffer_note(self):
    self.assertIsNone(hp.ragged_buffer_note(hp.Hparams()))
    self.assertIn("--ragged_buffer_factor=2", hp.ragged_buffer_note(hp.Hparams(expert=2)))
    self.assertIsNone(hp.ragged_buffer_note(hp.Hparams(expert=2, ragged_buffer_factor=2.0)))

  def test_device_counts(self):
    self.assertEqual(
        [hp.devices_in_device_type(t) for t in ("v5p-16", "v6e-16", "tpu7x-4x4x4", "tpu7x-2x2x1", "v5p", "x-y")],
        [8, 16, 128, 8, 0, 0],
    )
    # <platform>=<AxB...> names chips: as many JAX devices, two a chip on TPU7x (tpu7x=4x4x4 once counted 64).
    self.assertEqual(
        [hp.devices_in_device_type(t) for t in ("tpu7x=4x4x4", "v5p=2x2x2", "v6e=4x4", "v5p=2xb")], [128, 8, 16, 0]
    )

  def test_read_xla_flags_file(self):
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "x.flags")
      with open(path, "w", encoding="utf-8") as f:
        f.write("# comment\n\n--xla_a=true\n  --xla_b=65536  \n--xla_c=x=y\n")
      self.assertEqual(hp.read_xla_flags_file(path), {"xla_a": "true", "xla_b": "65536", "xla_c": "x=y"})
      for bad in ("xla_a=true", "--xla_a", "--=1"):
        with open(path, "w", encoding="utf-8") as f:
          f.write(bad + "\n")
        with self.assertRaisesRegex(ValueError, "expected --key=value"):
          hp.read_xla_flags_file(path)


class BatchSplitTest(unittest.TestCase):
  """--batch_split: every DeepSeek MoE layer runs MaxText's batch-split schedule (batch_split.py)."""

  def test_flag_parses_and_is_forwarded(self):
    """Off unless given; the launcher forwards it to the trainer either way (FORWARDED_FLAGS)."""
    self.assertFalse(hp.from_flags(parse([])).batch_split)
    self.assertTrue(hp.from_flags(parse(["--batch_split"])).batch_split)
    for batch_split in (True, False):
      want = hp.Hparams(num_layers=4, num_stages=2, expert=2, batch_split=batch_split)
      argv = hp.job_argv(hp.to_job_args(want))
      self.assertIn("--batch_split" if batch_split else "--nobatch_split", argv)
      self.assertEqual(hp.from_flags(parse(argv)), want)

  def test_only_the_deepseek_decoder_block(self):
    """Only DeepSeek's decoder block has MaxText's batch-split layer: another model is refused, not run unsplit."""
    for model_name, block in (
        ("simple", "simple_mlp"),
        ("llama3.1-8b", "llama2"),
        ("mixtral-8x7b", "mixtral"),
        ("qwen3-30b-a3b", "qwen3_moe"),
    ):
      with self.subTest(model_name=model_name):
        with self.assertRaisesRegex(
            ValueError,
            rf"--batch_split runs MaxText's DeepSeek batch-split layer.*; {re.escape(model_name)}'s is {block}\.",
        ):
          hp.Hparams(model_name=model_name, batch_split=True)
        self.assertFalse(hp.Hparams(model_name=model_name).batch_split)
    self.assertTrue(hp.Hparams(model_name="deepseek3-tiny", batch_split=True).batch_split)

  def test_its_maxtext_settings_follow_the_flag(self):
    """A --maxtext_overrides of use_batch_split_schedule, batch_split_factor or batch_split_use_megablox is refused,
    with --batch_split or without (OWNED_MAXTEXT_KEYS): the stage meshes, the weights' layout and the microbatch check
    follow the flag, and its routed experts must run on Megablox under Shardy MPMD."""
    for batch_split in (False, True):
      for owned in (
          "use_batch_split_schedule=true",
          "use_batch_split_schedule=false",
          "batch_split_factor=2",
          "batch_split_factor=4",
          "batch_split_use_megablox=true",
          "batch_split_use_megablox=false",
      ):
        with self.subTest(batch_split=batch_split, owned=owned):
          with self.assertRaisesRegex(
              ValueError, f"{owned.partition('=')[0]} is derived from the hyperparameters; set it with --batch_split"
          ):
            hp.Hparams(batch_split=batch_split, maxtext_overrides=(owned,))

  def test_refuses_dispatch_flags_its_layer_does_not_read(self):
    """MaxText's batch-split layer routes tokens its own way (all-gathered over `expert`, never dropped), so under
    --batch_split a token-dispatch flag it would ignore is refused, each one named; without it each is accepted."""
    stages = {"num_layers": 4, "num_stages": 2, "expert": 2}
    for changes, named in (
        ({"moe_dispatch": "ring_of_experts"}, "--moe_dispatch=ring_of_experts"),
        ({"ragged_buffer_factor": 2.0}, "--ragged_buffer_factor=2.0"),
        ({"num_moe_token_chunks": 2}, "--num_moe_token_chunks=2"),
    ):
      with self.subTest(named=named):
        with self.assertRaisesRegex(
            ValueError,
            rf"^--batch_split routes tokens with MaxText's batch-split layer, which does not read {re.escape(named)}:"
            r" leave them at their defaults\.$",
        ):
          hp.Hparams(**stages, **changes, batch_split=True)
        hp.Hparams(**stages, **changes)
    with self.assertRaisesRegex(
        ValueError, "does not read --moe_dispatch=ring_of_experts, --ragged_buffer_factor=2.0, --num_moe_token_chunks=2:"
    ):
      hp.Hparams(
          **stages, moe_dispatch="ring_of_experts", ragged_buffer_factor=2.0, num_moe_token_chunks=2, batch_split=True
      )
    # Their defaults are accepted, as is any other worst-case buffer (ragged_buffer_factor <= 0).
    for ragged_buffer_factor in (-1.0, 0.0):
      self.assertTrue(hp.Hparams(**stages, ragged_buffer_factor=ragged_buffer_factor, batch_split=True).batch_split)

  def test_no_ragged_buffer_note(self):
    """The note sizes MaxText's MoE dispatch buffers, which the batch-split layer does not use (and it refuses
    --ragged_buffer_factor): none under --batch_split, the same note as before without it."""
    self.assertIn("--ragged_buffer_factor=2", hp.ragged_buffer_note(hp.Hparams(expert=2)))
    self.assertIsNone(hp.ragged_buffer_note(hp.Hparams(expert=2, batch_split=True)))

  def test_microbatch_split_halves_each_devices_rows(self):
    """deepseek_batchsplit.split halves every device's shard of a microbatch, so under --batch_split each device needs
    an even number of its rows: a microbatch of 12 over 4 devices is even, but 3 rows a device are not."""

    def check(per_device_batch_size, num_microbatches, batch_split):
      hparams = hp.Hparams(
          num_microbatches=num_microbatches, per_device_batch_size=per_device_batch_size, batch_split=batch_split
      )
      hp.check_microbatch_split(hparams, devices_per_stage=4, data_parallel_size=4)

    check(4.0, 2, batch_split=True)  # 16 rows in 2 microbatches of 8: 2 rows a device
    check(2.0, 1, batch_split=True)  # 8 rows in 1 microbatch: 2 rows a device
    for per_device_batch_size, num_microbatches, rows, micro in ((3.0, 1, 3, 12), (2.0, 2, 1, 4)):
      with self.assertRaisesRegex(
          ValueError,
          rf"--batch_split halves each device's rows of a microbatch, and {micro} sequences over 4 devices leave"
          rf" {rows} a device",
      ):
        check(per_device_batch_size, num_microbatches, batch_split=True)
      check(per_device_batch_size, num_microbatches, batch_split=False)  # unchanged without the flag
    # A microbatch that does not divide over the devices is still refused as before (4 rows, microbatches of 2).
    with self.assertRaisesRegex(ValueError, "2 sequences per microbatch, which must be a multiple of the 4 devices"):
      check(1.0, 2, batch_split=True)
    # The launcher's check: 8 devices in 2 stages of fsdp 2 x expert 2.
    launched = {"num_layers": 4, "num_stages": 2, "expert": 2, "num_microbatches": 2, "batch_split": True}
    hp.check_microbatch_split_on(hp.Hparams(**launched, per_device_batch_size=4.0), 8)
    with self.assertRaisesRegex(ValueError, r"and 4 sequences over 4 devices leave 1 a device"):
      hp.check_microbatch_split_on(hp.Hparams(**launched, per_device_batch_size=2.0), 8)

  def test_launch_check_refuses_stages_without_a_batch_split_mesh(self):
    """check_microbatch_split_on refuses, before any job starts, the stages mesh_utils.create_stage_meshes builds no
    batch-split mesh (data x fsdp x expert) for: one of 1 device, which the layer does not run on, and one with devices
    left to tensor parallelism. Without --batch_split both are accepted, as before."""

    def check(num_devices, batch_split, **changes):
      hparams = hp.Hparams(
          num_layers=4, num_stages=2, num_microbatches=2, per_device_batch_size=4.0, batch_split=batch_split, **changes
      )
      hp.check_microbatch_split_on(hparams, num_devices)

    # 2 devices in 2 stages: 1 a stage (with 2 rows of each microbatch, which --batch_split could halve).
    with self.assertRaisesRegex(
        ValueError,
        r"^--batch_split needs at least 2 devices a stage: MaxText's batch-split layer does not run on a single"
        r" device\.$",
    ):
      check(2, batch_split=True)
    check(2, batch_split=False)
    # 8 devices in 2 stages: fsdp x expert takes 2 of a stage's 4, leaving 2 to tensor parallelism.
    for fsdp, expert in ((2, 1), (1, 2)):
      with self.subTest(fsdp=fsdp, expert=expert):
        with self.assertRaisesRegex(
            ValueError,
            rf"^--batch_split has no tensor parallelism: --fsdp x --expert \({fsdp} x {expert}\) must use all 4 devices"
            r" of a stage\.$",
        ):
          check(8, batch_split=True, fsdp=fsdp, expert=expert)
        check(8, batch_split=False, fsdp=fsdp, expert=expert)
    # fsdp x expert fills the stage: as given, or with fsdp=-1, every device expert does not take (1 at --expert=4).
    for fsdp, expert in ((2, 2), (4, 1), (-1, 1), (-1, 2), (-1, 4)):
      with self.subTest(fsdp=fsdp, expert=expert):
        check(8, batch_split=True, fsdp=fsdp, expert=expert)

  def test_launch_check_names_the_degree_a_batch_split_stage_cannot_take(self):
    """Under --batch_split check_microbatch_split_on names what a stage's devices cannot take, as it does for every run:
    an --expert (with fsdp=-1) or an --fsdp x --expert that does not divide them, not the message for devices left to
    tensor parallelism."""

    def check(fsdp, expert):
      # 8 devices in 2 stages: 4 a stage.
      hparams = hp.Hparams(
          num_layers=4,
          num_stages=2,
          num_microbatches=2,
          per_device_batch_size=4.0,
          fsdp=fsdp,
          expert=expert,
          batch_split=True,
      )
      hp.check_microbatch_split_on(hparams, 8)

    # A stage's 4 devices split over neither --expert=3 nor --expert=8 (fsdp=-1: every device expert does not take),
    # nor over fsdp x expert of 1 x 3, 2 x 3, 4 x 2 or 8 x 1.
    for fsdp, expert in ((-1, 3), (-1, 8)):
      with self.subTest(fsdp=fsdp, expert=expert):
        with self.assertRaisesRegex(
            ValueError, rf"^A stage's 4 devices \(8 in 2 stages\) do not split over expert={expert}\.$"
        ):
          check(fsdp, expert)
    for fsdp, expert in ((1, 3), (2, 3), (4, 2), (8, 1)):
      with self.subTest(fsdp=fsdp, expert=expert):
        with self.assertRaisesRegex(
            ValueError, rf"^A stage's 4 devices \(8 in 2 stages\) do not split over fsdp={fsdp} x expert={expert}\.$"
        ):
          check(fsdp, expert)


class ShardModeTest(unittest.TestCase):
  """--shard_mode: MaxText's sharding mode, auto (the default) or explicit (sharding in types)."""

  def test_flag_defaults_to_auto_and_is_forwarded(self):
    """Auto unless given; the launcher forwards it to the trainer either way (FORWARDED_FLAGS), and it parses back."""
    self.assertEqual(hp.Hparams().shard_mode, "auto")
    self.assertEqual(hp.from_flags(parse([])).shard_mode, "auto")
    self.assertEqual(hp.from_flags(parse(["--shard_mode=explicit"])).shard_mode, "explicit")
    self.assertEqual(hp.from_flags(parse(["--shard_mode=explicit", "--shard_mode=auto"])).shard_mode, "auto")
    for shard_mode in ("auto", "explicit"):
      with self.subTest(shard_mode=shard_mode):
        want = hp.Hparams(model_name="simple", num_layers=4, num_stages=2, shard_mode=shard_mode)
        argv = hp.job_argv(hp.to_job_args(want))
        self.assertEqual([a for a in argv if a.startswith("--shard_mode")], [f"--shard_mode={shard_mode}"])
        self.assertEqual(hp.from_flags(parse(argv)), want)

  def test_refuses_any_other_shard_mode(self):
    """Only MaxText's two spellings: the flag refuses anything else when it parses, and so do the hyperparameters."""
    for bad in ("manual", "Explicit", "AUTO", "explicit "):
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(
            ValueError, rf"^shard_mode must be one of \('auto', 'explicit'\), got {re.escape(repr(bad))}\.$"
        ):
          hp.Hparams(shard_mode=bad)
        with self.assertRaisesRegex(flags.IllegalFlagValueError, r"value should be one of <auto\|explicit>"):
          parse([f"--shard_mode={bad}"])

  def test_its_maxtext_setting_follows_the_flag(self):
    """A --maxtext_overrides of shard_mode is refused whatever --shard_mode says (OWNED_MAXTEXT_KEYS): the stage meshes'
    axis types follow the flag, and MaxText's layers would run in the other mode on them."""
    for shard_mode in ("auto", "explicit"):
      for value in ("auto", "explicit"):
        with self.subTest(shard_mode=shard_mode, value=value):
          with self.assertRaisesRegex(
              ValueError,
              rf"^maxtext_overrides entry 'shard_mode={value}': shard_mode is derived from the hyperparameters; set it"
              r" with --shard_mode \(the stage meshes' axis types follow it\)\.$",
          ):
            hp.Hparams(shard_mode=shard_mode, maxtext_overrides=(f"shard_mode={value}",))
    # As the trainer and the launcher build them, from the flags.
    with self.assertRaisesRegex(ValueError, "shard_mode is derived from the hyperparameters; set it with --shard_mode"):
      hp.from_flags(parse(["--shard_mode=explicit", "--maxtext_overrides=shard_mode=explicit"]))

  def test_explicit_tensor_parallelism_is_refused_for_deepseek_only(self):
    """MaxText's DeepSeek layer does not trace under sharding in types with a tensor axis, so
    check_explicit_tensor_parallelism refuses that, naming the tensor axis' size; DeepSeek without a tensor axis or
    under auto, and every other supported decoder block with one, are accepted."""
    deepseek = hp.Hparams(model_name="deepseek3-tiny", shard_mode="explicit")
    for tensor_size in (2, 4):
      with self.subTest(tensor_size=tensor_size):
        with self.assertRaisesRegex(
            ValueError,
            rf"^--shard_mode=explicit with tensor parallelism \({tensor_size} devices of a stage left for the tensor axis"
            r" by --fsdp x --expert\): MaxText's DeepSeek layer does not trace under sharding in types with a tensor"
            r" axis .* Give --fsdp x --expert the whole stage\.$",
        ):
          hp.check_explicit_tensor_parallelism(deepseek, tensor_size)
        hp.check_explicit_tensor_parallelism(dataclasses.replace(deepseek, shard_mode="auto"), tensor_size)
    hp.check_explicit_tensor_parallelism(deepseek, 1)
    for model_name in ("simple", "llama3.1-8b", "mistral-7b", "mixtral-8x7b", "qwen3-0.6b", "qwen3-30b-a3b"):
      with self.subTest(model_name=model_name):
        hp.check_explicit_tensor_parallelism(hp.Hparams(model_name=model_name, shard_mode="explicit"), 2)

  def test_launch_check_refuses_deepseek_explicit_tensor_parallelism(self):
    """check_microbatch_split_on refuses it before any job starts, for the tensor axis create_stage_meshes would leave:
    8 devices in 2 stages of 4, of which --fsdp x --expert takes fewer (fsdp=-1: every device --expert does not take).
    """

    def check(model_name, shard_mode, fsdp, expert):
      hparams = hp.Hparams(
          model_name=model_name,
          num_layers=4,
          num_stages=2,
          num_microbatches=2,
          per_device_batch_size=4.0,
          fsdp=fsdp,
          expert=expert,
          shard_mode=shard_mode,
      )
      hp.check_microbatch_split_on(hparams, 8)

    for fsdp, expert, tensor in ((2, 1, 2), (1, 2, 2), (1, 1, 4)):
      with self.subTest(fsdp=fsdp, expert=expert):
        with self.assertRaisesRegex(
            ValueError, rf"^--shard_mode=explicit with tensor parallelism \({tensor} devices of a stage left"
        ):
          check("deepseek3-tiny", "explicit", fsdp, expert)
        check("deepseek3-tiny", "auto", fsdp, expert)
        check("llama3.1-8b", "explicit", fsdp, expert)
    for fsdp, expert in ((-1, 1), (-1, 2), (2, 2), (4, 1), (1, 4)):
      with self.subTest(fsdp=fsdp, expert=expert):
        check("deepseek3-tiny", "explicit", fsdp, expert)


if __name__ == "__main__":
  unittest.main()
