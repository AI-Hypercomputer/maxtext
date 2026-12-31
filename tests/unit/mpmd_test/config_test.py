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

"""Tests for the MaxText settings the MPMD pipeline derives (config.py)."""

import re
import unittest

import jax
import pytest

from maxtext.common.common_types import DecoderBlockType
from maxtext.common.common_types import ShardMode
from maxtext.experimental.mpmd.partir import config
from maxtext.experimental.mpmd.partir import hparams as hp

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_config_test")

BASE = {"model_name": "deepseek3-tiny", "num_layers": 8, "num_stages": 4}

# deepseek3-tiny for --batch_split: its config's 3 dense layers, then 1 MoE layer. The config leaves DeepSeek's
# node-limited routing off, which MaxText's batch-split layer always runs (batch_split.check_config), so
# GROUPED_ROUTING routes over 4 groups of its 16 experts, 2 groups a token.
BATCH_SPLIT_BASE = {"model_name": "deepseek3-tiny", "num_layers": 4, "num_stages": 2}
GROUPED_ROUTING = ("n_routing_groups=4", "topk_routing_group=2")


def setUpModule():
  # MaxText checks its own pipeline's batch against the devices: 4 stages need 4 (per_device_batch_size 2 x 1 device
  # is not divisible into 4 pipeline microbatches).
  if len(jax.devices()) < 4:
    raise unittest.SkipTest("needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")


class RematTest(unittest.TestCase):

  def test_pipeline_parallelism_without_remat(self):
    """MaxText refuses remat_policy=none with ici_pipeline_parallelism > 1; the MPMD model keeps its own choice."""
    hparams = hp.Hparams(**BASE)
    cfg = config.build_maxtext_config(hparams)
    self.assertEqual(cfg.ici_pipeline_parallelism, 4)
    self.assertEqual((cfg.remat_policy, hparams.mpmd_remat_policy), ("full", "none"))
    hparams = hp.Hparams(**BASE, remat=True, remat_policy="minimal")
    cfg = config.build_maxtext_config(hparams)
    self.assertEqual((cfg.remat_policy, hparams.mpmd_remat_policy), ("minimal", "minimal"))
    # Only MaxText's own (typed) fields: a key added to get_keys() would not survive cfg.replace().
    self.assertFalse([key for key in cfg.get_keys() if key.startswith("mpmd_")])


class Float32TilesTest(unittest.TestCase):

  def test_float32_halves_the_gmm_tiles_and_overrides_still_win(self):
    bf16 = config.build_maxtext_config(hp.Hparams(**BASE))
    self.assertEqual((bf16.wi_tile_fwd_embed_dim, bf16.wo_tile_drhs_mlp_dim), (1024, 1024))
    f32 = config.build_maxtext_config(hp.Hparams(**BASE, maxtext_overrides=("dtype=float32",)))
    self.assertEqual(str(f32.dtype), "float32")
    for weight in ("wi", "wo"):
      for kernel in ("fwd", "dlhs", "drhs"):
        self.assertEqual(getattr(f32, f"{weight}_tile_{kernel}_embed_dim"), 512)
        self.assertEqual(getattr(f32, f"{weight}_tile_{kernel}_mlp_dim"), 512)
        self.assertEqual(getattr(f32, f"{weight}_tile_{kernel}_batch_seq"), 512)
    mine = config.build_maxtext_config(
        hp.Hparams(**BASE, maxtext_overrides=("dtype=float32", "wi_tile_fwd_embed_dim=256"))
    )
    self.assertEqual((mine.wi_tile_fwd_embed_dim, mine.wo_tile_fwd_embed_dim), (256, 512))


class BuildableTest(unittest.TestCase):

  # Each of _check_buildable's refusals: one setting each, the first's key named in the error.
  MODEL_REFUSALS = (
      ("use_m3_model=true",),
      ("trainable_position_size=16",),
      ("mhc_expansion_rate=2",),
      # The layers are built unquantized, while spmd_baseline's MaxText run would be quantized.
      ("quantization=int8",),
      ("prefetch_fsdp_weights=true",),
      ("lm_head_fsdp_as_vocab_tp=true",),
      ("tie_lm_head_cotangents=true",),
      ("cast_logits_to_fp32=false",),
      # fp8 weights: logits_dense quantized, or left in the compute dtype while the rest is fp8.
      ("weight_dtype=float8_e4m3fn",),
      ("weight_dtype=float8_e4m3fn", "unquantized_modules=[logits_dense]"),
  )
  # What MaxText's trainer adds to the model or the loss, each with the override the error's hint names.
  LEFT_OUT = (
      ("deepseek3-tiny", ("mtp_num_layers=1",), "mtp_num_layers", "0"),
      ("simple", ("use_untrainable_positional_embedding=true",), "use_untrainable_positional_embedding", "false"),
      ("deepseek3-tiny", ("load_balance_loss_weight=0.01",), "load_balance_loss_weight", "0"),
      ("simple", ("z_loss_multiplier=1e-4",), "z_loss_multiplier", "0"),
      ("deepseek3-tiny", ("routed_bias_update_rate=0.001",), "routed_bias_update_rate", "0"),
      # deepseek3-tiny's MLA with the sparse indexer, small enough for a sequence of 512 (and for MaxText's checks).
      (
          "deepseek3-tiny",
          ("use_indexer=true", "attention=dot_product", "indexer_topk=256", "indexer_n_heads=4")
          + ("indexer_loss_scaling_factor=0.01",),
          "indexer_loss_scaling_factor",
          "0",
      ),
  )

  def build(self, model_name, overrides):
    """`model_name`'s MaxText config for 4 layers in 2 stages, with `overrides`."""
    return config.build_maxtext_config(
        hp.Hparams(model_name=model_name, num_layers=4, num_stages=2, maxtext_overrides=overrides)
    )

  def check_model_refusals(self, refusals):
    """Each override set of `refusals` is refused, naming its first key."""
    for overrides in refusals:
      key = overrides[0].partition("=")[0]
      with self.assertRaisesRegex(ValueError, f"does not build {key}=", msg=overrides):
        self.build("simple", overrides)

  def check_left_out(self, cases):
    """Each (model, overrides, key, off) of `cases` is refused with the hint `key=off`, and builds with it."""
    for model_name, overrides, key, off in cases:
      with self.subTest(key=key):
        with self.assertRaisesRegex(
            ValueError, rf"\({key}=[^)]*\), which the MPMD step leaves out.* Pass --maxtext_overrides={key}={off} to"
        ):
          self.build(model_name, overrides)
        self.build(model_name, overrides + (f"{key}={off}",))  # the hint's override builds

  def test_every_supported_decoder_block_builds_its_config(self):
    for model_name, block in (
        ("simple", DecoderBlockType.SIMPLE_MLP),
        ("deepseek3-tiny", DecoderBlockType.DEEPSEEK),
        ("llama3.1-8b", DecoderBlockType.LLAMA2),
        ("mistral-7b", DecoderBlockType.MISTRAL),
        ("mixtral-8x7b", DecoderBlockType.MIXTRAL),
        ("qwen3-30b-a3b", DecoderBlockType.QWEN3_MOE),
    ):
      cfg = config.build_maxtext_config(hp.Hparams(model_name=model_name, num_layers=4, num_stages=2))
      self.assertEqual(cfg.decoder_block, block, model_name)

  def test_refuses_what_the_mpmd_model_does_not_build(self):
    tied = {"model_name": "qwen3-0.6b", "num_layers": 4, "num_stages": 4}
    with self.assertRaisesRegex(ValueError, "logits_via_embedding=false"):
      config.build_maxtext_config(hp.Hparams(**tied))
    untied = config.build_maxtext_config(hp.Hparams(**tied, maxtext_overrides=("logits_via_embedding=false",)))
    self.assertFalse(untied.logits_via_embedding)
    self.assertEqual(untied.decoder_block, DecoderBlockType.QWEN3)
    # A model of the m3 backend, quantization and an fp8 output head; every refusal on schedule.
    self.check_model_refusals([self.MODEL_REFUSALS[i] for i in (0, 3, 9)])

  @pytest.mark.scheduled_only  # every PR: test_refuses_what_the_mpmd_model_does_not_build's three
  def test_refuses_each_setting_the_mpmd_model_does_not_build(self):
    self.check_model_refusals(self.MODEL_REFUSALS)

  def test_refuses_what_the_mpmd_step_leaves_out(self):
    """The MPMD step trains on the token cross-entropy alone, without an MTP block or a sinusoidal embedding (each
    term the step leaves out, on schedule: test_refuses_each_term_the_mpmd_step_leaves_out)."""
    self.check_left_out(self.LEFT_OUT[:2])
    # The load-balance loss is in qwen3-235b-a22b's own config.
    with self.assertRaisesRegex(ValueError, r"MoE load-balance loss \(load_balance_loss_weight=0.001\)"):
      self.build("qwen3-235b-a22b", ())
    with self.assertRaisesRegex(ValueError, r"\(mtp_num_layers=1\) and the z-loss .* to train without them"):
      self.build("deepseek3-tiny", ("mtp_num_layers=1", "z_loss_multiplier=1e-4"))

  @pytest.mark.scheduled_only  # every PR: test_refuses_what_the_mpmd_step_leaves_out
  def test_refuses_each_term_the_mpmd_step_leaves_out(self):
    build = self.build
    self.check_left_out(self.LEFT_OUT)
    # The load-balance loss is in qwen3-235b-a22b's own config.
    with self.assertRaisesRegex(ValueError, r"MoE load-balance loss \(load_balance_loss_weight=0.001\)"):
      build("qwen3-235b-a22b", ())
    self.assertEqual(build("qwen3-235b-a22b", ("load_balance_loss_weight=0",)).decoder_block, DecoderBlockType.QWEN3_MOE)
    with self.assertRaisesRegex(ValueError, r"\(mtp_num_layers=1\) and the z-loss .* to train without them"):
      build("deepseek3-tiny", ("mtp_num_layers=1", "z_loss_multiplier=1e-4"))
    # max_utils.cross_entropy_with_logits adds z_loss_multiplier * log(z)^2 whatever its sign.
    with self.assertRaisesRegex(ValueError, r"the z-loss \(z_loss_multiplier=-0\.0001\), which"):
      build("simple", ("z_loss_multiplier=-1e-4",))
    # Only where MaxText's trainer adds the term: a dense model has no MoE loss, a fixed routing bias no updates, and
    # the indexer's loss needs the indexer.
    build("llama3.1-8b", ("load_balance_loss_weight=0.01",))
    build("deepseek3-tiny", ("routed_bias=false", "routed_bias_update_rate=0.001"))
    build("deepseek3-tiny", ("indexer_loss_scaling_factor=0.01",))

  def test_the_decoder_block_is_maxtexts(self):
    """A named model's block is the one pyconfig resolves from its config; config.py names only simple_mlp's."""
    mistral = hp.Hparams(model_name="mistral-7b", num_layers=4, num_stages=2)
    with self.assertRaisesRegex(ValueError, "MaxText resolved decoder_block=llama2, but"):
      config.build_maxtext_config(mistral, overrides={"decoder_block": "llama2"})
    self.assertEqual(config.build_maxtext_config(mistral).decoder_block, DecoderBlockType.MISTRAL)


class BatchSplitTest(unittest.TestCase):

  def test_turns_on_maxtexts_batch_split_schedule(self):
    """--batch_split sets use_batch_split_schedule with the factor MaxText's batch-split MoE block splits in (2), and
    runs its routed experts on Megablox: Shardy MPMD would expand the schedule's jax.lax.ragged_dot into dense matmuls
    over every local expert."""
    hparams = hp.Hparams(**BATCH_SPLIT_BASE, batch_split=True, maxtext_overrides=GROUPED_ROUTING)
    cfg = config.build_maxtext_config(hparams)
    self.assertEqual(
        (cfg.use_batch_split_schedule, cfg.batch_split_factor, cfg.batch_split_use_megablox), (True, 2, True)
    )
    self.assertRegex(config.describe(cfg, hparams), r"(?m)^  batch_split +: True$")
    hparams = hp.Hparams(**BATCH_SPLIT_BASE, maxtext_overrides=GROUPED_ROUTING)
    cfg = config.build_maxtext_config(hparams)
    self.assertEqual((cfg.use_batch_split_schedule, cfg.batch_split_use_megablox), (False, False))
    self.assertRegex(config.describe(cfg, hparams), r"(?m)^  batch_split +: False$")

  def test_the_flag_decides_not_the_model_config(self):
    """deepseek3-671b-batchsplit's config turns use_batch_split_schedule on (and shard_mode=explicit): without
    --batch_split the schedule is off, matching the stage meshes and the weights' layout, which follow the flag; with
    it, it is on with the factor and Megablox as for any other model. Its shard_mode follows --shard_mode too."""
    model = {"model_name": "deepseek3-671b-batchsplit", "num_layers": 4, "num_stages": 2}
    for batch_split, want in ((False, (False, 1, False)), (True, (True, 2, True))):
      with self.subTest(batch_split=batch_split):
        cfg = config.build_maxtext_config(hp.Hparams(**model, batch_split=batch_split))
        self.assertEqual((cfg.use_batch_split_schedule, cfg.batch_split_factor, cfg.batch_split_use_megablox), want)
        self.assertEqual(cfg.shard_mode, ShardMode.AUTO)

  def assert_refused_only_with_the_flag(self, overrides, named, needs=None):
    """Asserts that batch_split.check_config refuses deepseek3-tiny with `overrides` under --batch_split, naming the
    setting and value `named` (as MaxText's config prints it) and, if given, the value it `needs`, and that the same
    config builds without the flag."""
    need = "" if needs is None else rf"{re.escape(needs)}\)"
    with self.assertRaisesRegex(
        ValueError,
        rf"^deepseek3-tiny: MaxText's batch-split layer \(--batch_split\) computes DeepSeek-V3's MoE layer and would"
        rf" not compute (.*; )?{re.escape(named)} \(needs {need}",
    ):
      config.build_maxtext_config(hp.Hparams(**BATCH_SPLIT_BASE, batch_split=True, maxtext_overrides=overrides))
    config.build_maxtext_config(hp.Hparams(**BATCH_SPLIT_BASE, maxtext_overrides=overrides))

  def test_refuses_routing_the_batch_split_layer_does_not_run(self):
    """The layer always routes node-limited (deepseek_batchsplit.expert_group_mask): it scores each of
    n_routing_groups equal groups by its top 2 experts and routes a token to experts of its topk_routing_group best."""
    for overrides, named in (
        ((), "n_routing_groups=-1"),  # deepseek3-tiny's own config: no node-limited routing
        (("n_routing_groups=3", "topk_routing_group=2"), "n_routing_groups=3"),  # does not divide 16 experts
        (("n_routing_groups=16", "topk_routing_group=8"), "n_routing_groups=16"),  # groups of 1 expert
        # 1 group of 4 experts holds fewer than the 8 a token is routed to.
        (("n_routing_groups=4", "topk_routing_group=1"), "topk_routing_group=1"),
    ):
      with self.subTest(named=named):
        self.assert_refused_only_with_the_flag(overrides, named)

  def test_refuses_layers_the_batch_split_layer_does_not_compute(self):
    """It computes DeepSeek-V3's MoE layer: MLA with a query LoRA, sigmoid routing with a bias, a dropless SiLU MoE
    with a shared expert, no hyper-connections, no indexer."""
    indexer = ("use_indexer=true", "attention=dot_product", "indexer_topk=256", "indexer_n_heads=4")
    for overrides, named in (
        (("routed_score_func=softmax",), "routed_score_func=softmax"),
        (("routed_bias=false",), "routed_bias=False"),
        (("mhc_expansion_rate=4",), "mhc_expansion_rate=4"),
        (("q_lora_rank=0",), "q_lora_rank=0"),
        (("attention_type=global",), "attention_type=global"),
        (("capacity_factor=1.0",), "capacity_factor=1.0"),
        (("shared_experts=0",), "shared_experts=0"),
        (("mlp_activations=[gelu,linear]",), "mlp_activations=['gelu', 'linear']"),
        (("use_gather_mosaic_kernel=true",), "use_gather_mosaic_kernel=True"),
        (indexer, "use_indexer=True"),
    ):
      with self.subTest(named=named):
        self.assert_refused_only_with_the_flag(GROUPED_ROUTING + overrides, named)

  def test_refuses_settings_only_maxtexts_own_layers_read(self):
    """The batch-split layer computes as DeepSeek-V3 is configured whatever these say: its router multiplies in the
    compute dtype, its Splash attention has no soft cap, its SiLU is not clamped, and its YaRN rotates interleaved
    pairs, truncates the correction range and does not scale its output. Each other value is refused, naming the
    value the layer needs; those values themselves are accepted, the clamp's bound (0) included."""
    for overrides, named, needs in (
        (("float32_gate_logits=true",), "float32_gate_logits=True", "false"),
        (("attn_logits_soft_cap=50.0",), "attn_logits_soft_cap=50.0", "0"),
        (("mlp_activations_limit=7.0",), "mlp_activations_limit=7.0", "<= 0"),
        (("rope_interleave=false",), "rope_interleave=False", "true"),
        (("rope_truncate=false",), "rope_truncate=False", "true"),
        (("rope_attention_scaling=true",), "rope_attention_scaling=True", "false"),
    ):
      with self.subTest(named=named):
        self.assert_refused_only_with_the_flag(GROUPED_ROUTING + overrides, named, needs)
    needed = (
        "float32_gate_logits=false",
        "attn_logits_soft_cap=0",
        "mlp_activations_limit=0",
        "rope_interleave=true",
        "rope_truncate=true",
        "rope_attention_scaling=false",
    )
    cfg = config.build_maxtext_config(
        hp.Hparams(**BATCH_SPLIT_BASE, batch_split=True, maxtext_overrides=GROUPED_ROUTING + needed)
    )
    self.assertEqual(cfg.mlp_activations_limit, 0)

  def test_describe_says_what_the_batch_split_layers_do_instead(self):
    """The run's summary says how the batch-split layers route tokens in place of --moe_dispatch (an all-gather over
    expert) and that the MPMD remat policy, whichever it is, does not reach them; without the flag both lines are as
    before."""
    for batch_split, remat, dispatch, policy in (
        (True, False, r"all-gather over expert \(MaxText's batch-split layer\)", "none"),
        (True, True, r"all-gather over expert \(MaxText's batch-split layer\)", "minimal"),
        (False, True, r"ragged_a2a \(ragged_buffer_factor=-1\.0, num_moe_token_chunks=1\)", "minimal"),
    ):
      with self.subTest(batch_split=batch_split, remat=remat):
        hparams = hp.Hparams(
            **BATCH_SPLIT_BASE,
            batch_split=batch_split,
            remat=remat,
            remat_policy="minimal",
            maxtext_overrides=GROUPED_ROUTING,
        )
        summary = config.describe(config.build_maxtext_config(hparams), hparams)
        self.assertRegex(summary, rf"(?m)^  moe_dispatch +: {dispatch}$")
        not_its_layers = r" \(not the batch-split layers, which keep their own residuals\)" if batch_split else ""
        self.assertRegex(summary, rf"(?m)^  remat_policy \(MPMD\) +: {policy}{not_its_layers}$")

  def test_refuses_a_model_without_moe_layers(self):
    """Only MoE layers are split: a DeepSeek model with none (all dense, or a single expert) is refused."""
    for first_num_dense_layers, overrides in ((4, ()), (-1, ("num_experts=1",))):
      hparams = {**BATCH_SPLIT_BASE, "first_num_dense_layers": first_num_dense_layers}
      with self.subTest(first_num_dense_layers=first_num_dense_layers, overrides=overrides):
        with self.assertRaisesRegex(
            ValueError, "^deepseek3-tiny: --batch_split splits MoE layers, and this model has none"
        ):
          config.build_maxtext_config(
              hp.Hparams(**hparams, batch_split=True, maxtext_overrides=GROUPED_ROUTING + overrides)
          )
        config.build_maxtext_config(hp.Hparams(**hparams, maxtext_overrides=GROUPED_ROUTING + overrides))


class ShardModeTest(unittest.TestCase):
  """--shard_mode: the MaxText config the MPMD model is built from runs in the flag's sharding mode."""

  def test_passes_shard_mode_to_maxtext(self):
    """explicit is no longer refused: MaxText's shard_mode is the flag's, and the run's summary names it."""
    for model_name in ("simple", "deepseek3-tiny"):
      for shard_mode, want in (("auto", ShardMode.AUTO), ("explicit", ShardMode.EXPLICIT)):
        with self.subTest(model_name=model_name, shard_mode=shard_mode):
          hparams = hp.Hparams(model_name=model_name, num_layers=4, num_stages=2, shard_mode=shard_mode)
          cfg = config.build_maxtext_config(hparams)
          self.assertEqual(cfg.shard_mode, want)
          self.assertRegex(config.describe(cfg, hparams), rf"(?m)^  shard_mode +: {shard_mode}$")

  def test_a_model_configs_shard_mode_follows_the_flag(self):
    """deepseek3-671b-batchsplit's config sets shard_mode=explicit: the MPMD run takes --shard_mode's either way."""
    model = {"model_name": "deepseek3-671b-batchsplit", "num_layers": 4, "num_stages": 2}
    for shard_mode, want in (("auto", ShardMode.AUTO), ("explicit", ShardMode.EXPLICIT)):
      with self.subTest(shard_mode=shard_mode):
        self.assertEqual(config.build_maxtext_config(hp.Hparams(**model, shard_mode=shard_mode)).shard_mode, want)

  def test_the_output_heads_weight_gradient_order_is_maxtexts(self):
    """MaxText resolves lm_head_weight_grad_in_kernel_order on for an untied head under explicit sharding, off under
    auto; the MPMD output head mirrors it, so neither that nor an explicit value is refused any more."""
    simple = {"model_name": "simple", "num_layers": 4, "num_stages": 2}
    for shard_mode, want in (("auto", False), ("explicit", True)):
      with self.subTest(shard_mode=shard_mode):
        cfg = config.build_maxtext_config(hp.Hparams(**simple, shard_mode=shard_mode))
        self.assertIs(bool(cfg.lm_head_weight_grad_in_kernel_order), want)
    for value in ("true", "false"):
      with self.subTest(value=value):
        overrides = (f"lm_head_weight_grad_in_kernel_order={value}",)
        cfg = config.build_maxtext_config(hp.Hparams(**simple, maxtext_overrides=overrides))
        self.assertIs(bool(cfg.lm_head_weight_grad_in_kernel_order), value == "true")

  def test_refuses_dense_matmul_moe_with_expert_parallelism_under_explicit_sharding(self):
    """MaxText's dense-matmul MoE does not trace under sharding in types when the expert axis also shards the batch:
    --expert > 1 with sparse_matmul=false is refused for an MoE model, naming the degree; under auto, at --expert=1,
    with sparse_matmul (the default), for a dense model, for a DeepSeek model whose layers are all dense, or under
    --batch_split (whose MoE layers are MaxText's batch-split layer, which reads no sparse_matmul) it builds."""
    dense_matmul = ("sparse_matmul=false",)
    for model_name in ("mixtral-8x7b", "deepseek3-tiny"):
      with self.subTest(model_name=model_name):
        with self.assertRaisesRegex(
            ValueError,
            rf"^{model_name}: --shard_mode=explicit with --expert=2 and sparse_matmul=false: MaxText's dense-matmul MoE"
            r" .* Use sparse_matmul=true \(the default\), --expert=1 or --shard_mode=auto\.$",
        ):
          config.build_maxtext_config(
              hp.Hparams(
                  model_name=model_name,
                  num_layers=4,
                  num_stages=2,
                  expert=2,
                  shard_mode="explicit",
                  maxtext_overrides=dense_matmul,
              )
          )
    mixtral = {"model_name": "mixtral-8x7b", "num_layers": 4, "num_stages": 2, "expert": 2, "shard_mode": "explicit"}
    for changes in (
        {"shard_mode": "auto", "maxtext_overrides": dense_matmul},
        {"expert": 1, "maxtext_overrides": dense_matmul},
        {},
        {"model_name": "llama3.1-8b", "maxtext_overrides": dense_matmul},
        # deepseek3-tiny's first 3 layers are dense.
        {"model_name": "deepseek3-tiny", "num_layers": 2, "maxtext_overrides": dense_matmul},
        {
            "model_name": "deepseek3-tiny",
            "batch_split": True,
            "maxtext_overrides": dense_matmul + ("n_routing_groups=4", "topk_routing_group=2"),
        },
    ):
      with self.subTest(**changes):
        config.build_maxtext_config(hp.Hparams(**{**mixtral, **changes}))

  def test_refuses_what_crashes_shardy_mpmd_under_explicit_sharding(self):
    """Llama-3.1's RoPE scaling under explicit sharding, with --remat and a zero-bubble schedule, segfaults Shardy
    MPMD's import pipeline: refused, for every zero-bubble schedule; with any one of the four left out it builds."""
    crash = {"model_name": "llama3.1-8b", "num_layers": 4, "num_stages": 2, "shard_mode": "explicit", "remat": True}
    zero_bubble = [name for name in hp.USABLE_SCHEDULES if name.startswith("ZERO_BUBBLE_")]
    self.assertGreaterEqual(len(zero_bubble), 2)
    # Every zero-bubble schedule, and one by the short name the flag also takes.
    for schedule, name in (*((name, name) for name in zero_bubble), ("ZB-H1", "ZERO_BUBBLE_H1")):
      with self.subTest(schedule=schedule):
        with self.assertRaisesRegex(
            ValueError,
            rf"^llama3\.1-8b: --shard_mode=explicit with a zero-bubble schedule \({name}\) and --remat crashes Shardy"
            r" MPMD .* Use 1F1B or GPipe, --shard_mode=auto, no --remat, or another RoPE"
            r" \(--maxtext_overrides=rope_use_scale=false\)\.$",
        ):
          config.build_maxtext_config(hp.Hparams(**crash, pipeline_schedule=schedule))
    for changes in (
        {"shard_mode": "auto"},
        {"remat": False},
        {"pipeline_schedule": "1F1B"},
        {"maxtext_overrides": ("rope_use_scale=false",)},
    ):
      with self.subTest(**changes):
        config.build_maxtext_config(hp.Hparams(**{**crash, "pipeline_schedule": "ZB-H1", **changes}))

  def test_refuses_deepseek_remat_policies_that_crash_shardy_mpmd_under_explicit_sharding(self):
    """DeepSeek's layers under explicit sharding, with a zero-bubble schedule and a remat policy that saves more than
    their output projections, segfault Shardy MPMD's import pipeline too (exit 139 lowering deepseek3-tiny at PP=2 on 4
    CPU devices, at EP=2 and at FSDP=2, for 7 of the 9 policies): refused, naming the policy and the two that lower;
    with full or save_out_proj, or any one of the other three left out, it builds. The other blocks build under every
    policy (and lower: simple, llama without its RoPE scaling, mistral, qwen3, mixtral and qwen3_moe)."""
    self.assertEqual(config.EXPLICIT_ZERO_BUBBLE_DEEPSEEK_POLICIES, ("full", "save_out_proj"))
    deepseek = {
        "model_name": "deepseek3-tiny",
        "num_layers": 4,
        "num_stages": 2,
        "shard_mode": "explicit",
        "remat": True,
        "pipeline_schedule": "ZB-H1",
    }
    for policy in hp.REMAT_POLICIES:
      with self.subTest(policy=policy):
        hparams = hp.Hparams(**deepseek, remat_policy=policy)
        if policy in config.EXPLICIT_ZERO_BUBBLE_DEEPSEEK_POLICIES:
          config.build_maxtext_config(hparams)
          continue
        with self.assertRaisesRegex(
            ValueError,
            rf"^deepseek3-tiny: --shard_mode=explicit with a zero-bubble schedule \(ZERO_BUBBLE_H1\) and"
            rf" --remat_policy={policy} crashes Shardy MPMD .* on DeepSeek's layers\. Use --remat_policy=full or"
            r" save_out_proj, 1F1B or GPipe, --shard_mode=auto, or no --remat\.$",
        ):
          config.build_maxtext_config(hparams)
    for changes in (
        {"shard_mode": "auto"},
        {"remat": False},
        {"pipeline_schedule": "1F1B"},
    ):
      with self.subTest(**changes):
        config.build_maxtext_config(hp.Hparams(**{**deepseek, "remat_policy": "minimal", **changes}))
    others = (
        ("simple", ()),
        ("llama3.1-8b", ("rope_use_scale=false",)),
        ("mistral-7b", ()),
        ("qwen3-8b", ()),
        ("mixtral-8x7b", ()),
        ("qwen3-30b-a3b", ("load_balance_loss_weight=0",)),
    )
    for model_name, overrides in others:
      for policy in hp.REMAT_POLICIES:
        with self.subTest(model_name=model_name, policy=policy):
          config.build_maxtext_config(
              hp.Hparams(**{**deepseek, "model_name": model_name, "maxtext_overrides": overrides, "remat_policy": policy})
          )

  def test_refuses_llama31_rope_on_another_model_too(self):
    """qwen3-8b and mistral-7b with rope_type=llama3.1 segfault Shardy MPMD the same way (exit 139 lowering them at
    PP=2 on 4 CPU devices under explicit sharding, --remat and ZB-H1), and are refused as llama3.1-8b is. MaxText's
    rope_type is a RopeType, whose str() is "RopeType.LLAMA3_1": the check reads its value, as MaxText does."""
    built = []
    for model_name in ("qwen3-8b", "mistral-7b"):
      hparams = hp.Hparams(
          model_name=model_name,
          num_layers=4,
          num_stages=2,
          shard_mode="explicit",
          remat=True,
          pipeline_schedule="ZB-H1",
          maxtext_overrides=("rope_type=llama3.1",),
      )
      try:
        config.build_maxtext_config(hparams)
      except ValueError as error:
        self.assertIn("crashes Shardy MPMD", str(error))
      else:
        built.append(model_name)
    self.assertEqual(built, [])


if __name__ == "__main__":
  unittest.main()
