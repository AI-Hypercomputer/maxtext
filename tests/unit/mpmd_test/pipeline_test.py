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

"""Lowering tests of the Shardy MPMD pipeline on 4 CPU devices (under --shard_mode=explicit too), and tests of the
last-stage merge rule on made-up fragment infos and of the IFRT IR rewrite on a synthetic program.

Shardy MPMD's IFRT IR program compiles only on Pathways, so these stop at the lowered program. The lowering and
merge-rule tests need the shardy-mpmd frontend (see sdy_mpmd_compat.py) and skip without it.
"""

import collections
import dataclasses
import functools
import itertools
import re
from typing import Any
import unittest
from unittest import mock

import jax
import pytest

from maxtext.experimental.mpmd.partir import hparams as hp
from maxtext.experimental.mpmd.partir import mesh_utils
from maxtext.experimental.mpmd.partir import pipeline as pl

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_pipeline_test")

try:
  from maxtext.experimental.mpmd.partir import models
  from maxtext.experimental.mpmd.partir import runner
  from maxtext.experimental.mpmd.partir import train_compile
  from maxtext.experimental.mpmd.partir.sdy_mpmd_compat import mpmd
  from maxtext.experimental.mpmd.partir.sdy_mpmd_compat import shardy_pipeline

  _SKIP = ""
except ModuleNotFoundError as error:  # shardy-mpmd is an optional dependency
  if not (error.name or "").startswith("shardy"):
    raise
  _SKIP = f"needs shardy-mpmd: {error}"


def cpu_devices(count):
  """The first `count` CPU devices, or a skip when there are fewer."""
  devices = jax.devices("cpu")
  if len(devices) < count:
    raise unittest.SkipTest(f"needs {count} CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count={count})")
  return devices[:count]


def lower(split_bwd_fragments=None, **kw):
  """Lowers the simple model's training step, at PP=2 x FSDP=2 unless `kw` says otherwise; returns (lowered, runnable).

  `split_bwd_fragments`, when not None, overrides the plan's `mpmd_split_bwd_fragments` partitioning option.
  """
  hparams = hp.Hparams(
      **{
          "model_name": "simple",
          "num_layers": 4,
          "num_stages": 2,
          "num_microbatches": 4,
          "per_device_batch_size": 2.0,
          "max_target_length": 64,
          **kw,
      }
  )
  run = runner.build(hparams, devices=cpu_devices(4), abstract=True)
  config = run.plan.mpmd_config
  if split_bwd_fragments is not None:
    options = {**config.partitioning_options, "mpmd_split_bwd_fragments": split_bwd_fragments}
    config = dataclasses.replace(config, partitioning_options=options)
  lowered = mpmd.jit(
      run.train_step,
      mpmd_config=config,
      in_shardings=run.in_shardings,
      out_shardings=run.out_shardings,
      donate_argnums=(0,),
  ).lower(run.state, run.batch)
  return lowered, run


_FRAGMENT_CALL_RE = re.compile(
    r'^\s*(%\w+)(?::\d+)? = mpmd\.fragment_call<mesh="(\w+)", origin=\[([^\]]*)\]> @([\w.$]+)\('
)
_TRANSFER_RE = re.compile(r"mpmd\.transfer (%\w+)")
_CONTRACTING_DIMS_RE = re.compile(r"stablehlo\.dot_general .*contracting_dims = \[([\d, ]*)\] x")


@dataclasses.dataclass(frozen=True, order=True)
class Fragment:
  """A fragment call of the partitioned MPMD module's @main.

  Attributes:
    kind: "F" (every origin a forward), "B" (every origin a backward, transpose count 1) or "FB" (merged).
    transferred: Whether one of its results goes to another mesh.
    weight_dots: dot_generals that contract two dimensions of each operand: the rows and positions of the simple
      model's [rows, positions, features] activations, dW = X^T dY.
    other_dots: The other dot_generals (forward, dX = dY W^T), which contract one dimension or none.
  """

  kind: str
  transferred: bool
  weight_dots: int
  other_dots: int


def fragments(lowered):
  """Each mesh's fragment calls (no pre_m / post_m), in program order, as `Fragment`s."""
  text = lowered.as_text(dialect="mpmd")
  main = text[text.index("func.func public @main(") :]
  main = main[: main.index("\n  }\n")]
  transferred = set(_TRANSFER_RE.findall(main))
  calls = {}
  for line in main.splitlines():
    match = _FRAGMENT_CALL_RE.match(line)
    if not match or re.search(r'"(pre|post)_m\d+"', match.group(3)):
      continue
    result, mesh, origins, callee = match.groups()
    backward = re.findall(r'"\w+"(\(1\))?', origins)
    kind = "B" if all(backward) else "FB" if any(backward) else "F"
    start = text.index(f"func.func @{callee}(")
    body = text[start : text.index("\n  }\n", start)]
    contracted = [len([d for d in dims.split(",") if d.strip()]) for dims in _CONTRACTING_DIMS_RE.findall(body)]
    weight = contracted.count(2)
    calls.setdefault(mesh, []).append(Fragment(kind, result in transferred, weight, len(contracted) - weight))
  return calls


# PP=4 on the 4 CPU devices, one a stage: 4 microbatches of 2 sequences.
_PP4 = {"num_stages": 4, "per_device_batch_size": 8.0}


def dot_totals(mesh_fragments):
  """(weight-gradient dots, other dots) over a mesh's fragments."""
  return sum(f.weight_dots for f in mesh_fragments), sum(f.other_dots for f in mesh_fragments)


def leading_forwards(mesh_fragments):
  """The forwards a mesh runs before its first fragment with a backward in it."""
  return next((i for i, f in enumerate(mesh_fragments) if f.kind != "F"), len(mesh_fragments))


# The --shard_mode=explicit lowering tests' models, at PP=2 on the 4 CPU devices (2 a stage) and width 128: 2 microbatches
# of 2 rows of 32 positions a step. The MoE models run their experts at --expert=2, the stage's 2 devices; the others
# FSDP over them. {model: (its other hyperparameters, the mesh axis a stage splits a microbatch's rows over)}.
_EXPLICIT_SMALL = {
    "num_layers": 4,
    "num_stages": 2,
    "num_microbatches": 2,
    "per_device_batch_size": 2.0,
    "max_target_length": 32,
    "emb_dim": 128,
    "mlp_dim": 256,
    "vocab_size": 512,
}
_EXPLICIT_MODELS = {
    "simple": ({}, "fsdp"),
    "llama3.1-8b": ({}, "fsdp"),
    "mistral-7b": ({}, "fsdp"),
    "qwen3-8b": ({}, "fsdp"),
    "deepseek3-tiny": ({"expert": 2}, "expert"),
    "mixtral-8x7b": ({"expert": 2}, "expert"),
    "qwen3-30b-a3b": ({"expert": 2, "maxtext_overrides": ("load_balance_loss_weight=0",)}, "expert"),
}
_ROWS, _POSITIONS = 2, 32  # of a microbatch

_SDY_SHARDING = r"(\[[^>]*\])"  # a sdy sharding's dimensions, e.g. [{}, {"fsdp"}]
_MAIN_INPUT_RE = re.compile(r"(%arg\d+): tensor<[^>]*> \{sdy\.sharding = #sdy\.sharding<@mesh, " + _SDY_SHARDING + ">")
_PREGATHER_RE = re.compile(r'mpmd\.named_computation<"(pre_m\d+)"> \(([^)]*)\) \(([^)]*)\) \{$')
_CONSTRAINT_RE = re.compile(
    r"sdy\.sharding_constraint (%[\w#]+) <@mesh, " + _SDY_SHARDING + r"> : tensor<([\dx]+)x(\w+)>"
)
_TRANSFER_TYPE_RE = re.compile(
    r'mpmd\.transfer %[\w#]+ : \(!mpmd\.mesh_tensor<"(m\d+)", tensor<([\dx]+)x\w+>, sharding=<@mesh, '
    + _SDY_SHARDING
    + r'>>\) -> !mpmd\.mesh_tensor<"(m\d+)"'
)


def lower_with_runner_uncached(hparams):
  """Lowers `hparams`' step with Runnable.lower, as train_compile does, on 4 CPU devices; returns (lowered, runnable)."""
  run = runner.build(hparams, devices=cpu_devices(4), abstract=True, check_microbatches=True)
  return run.lower(), run


@functools.cache
def lower_with_runner(model_name, shard_mode="explicit"):
  """lower_with_runner_uncached for `model_name` from _EXPLICIT_MODELS, once a process."""
  changes, _ = _EXPLICIT_MODELS[model_name]
  return lower_with_runner_uncached(
      hp.Hparams(model_name=model_name, shard_mode=shard_mode, **_EXPLICIT_SMALL, **changes)
  )


def main_input_shardings(stablehlo):
  """{%argN: its sdy sharding} of the lowered program's inputs: mpmd.jit's in_shardings."""
  (signature,) = [line for line in stablehlo.splitlines() if line.lstrip().startswith("func.func public @main(")]
  return dict(_MAIN_INPUT_RE.findall(signature.split(") -> (", 1)[0]))


def pregather_types(stablehlo):
  """{pre_m<s>: [(input, its in_sharding, the sharding the pre-gather's trace types it with, or None)]}.

  Each stage's pre-gather (models.pregather_params) takes the stage's FSDP-sharded parameters, the step's inputs, and
  gathers them: under explicit sharding each argument's type, which the lowering states as a sharding constraint on
  it, is the sharding the trace gave that input.
  """
  inputs = main_input_shardings(stablehlo)
  lines = stablehlo.splitlines()
  out = {}
  for index, line in enumerate(lines):
    match = _PREGATHER_RE.search(line)
    if not match:
      continue
    name, operands, arguments = match.groups()
    types = {}
    for body_line in itertools.takewhile(lambda body_line: "mpmd.return" not in body_line, lines[index + 1 :]):
      constraint = _CONSTRAINT_RE.search(body_line)
      if constraint:
        types.setdefault(constraint.group(1), constraint.group(2))
    out[name] = [
        (operand, inputs.get(operand), types.get(argument))
        for operand, argument in zip(re.findall(r"%[\w#]+", operands), re.findall(r"(%arg\d+):", arguments), strict=True)
    ]
  return out


def activation_types(stablehlo):
  """How many times the program types a microbatch's activations ([rows, positions, ...]) with each sharding."""
  return collections.Counter(
      f"{sharding} : tensor<{dims}x{dtype}>"
      for _, sharding, dims, dtype in _CONSTRAINT_RE.findall(stablehlo)
      if dims.split("x")[:2] == [str(_ROWS), str(_POSITIONS)]
  )


# A synthetic @main: call @a's outputs 0 and 2 and call @b's output go to the other mesh in one merged CopyArrays,
# whose outputs @c and the return use; @c's output comes back in a copy of its own.
_A = "!ifrt.array<tensor<2xf32>, #sp, [0, 1]>"
_B = "!ifrt.array<tensor<2xf32>, #sp, [2, 3]>"
_HEADER = f"""module @jit_f attributes {{ifrt.num_devices = 4 : i32}} {{
  func.func public @main(%arg0: {_A}) -> ({_B}, {_B}, {_B}, {_A}) attributes {{ifrt.function}} {{
"""
_FOOTER = """  }
}
"""
_MERGED = f"""    %a:3, %ca = ifrt.Call @a::@main(%arg0) on devices [0, 1] : ({_A}) -> ({_A}, {_A}, {_A})
    %b, %cb = ifrt.Call @b::@main(%arg0) after %ca on devices [0, 1] : ({_A}) -> {_A}
    %t:3, %ct = ifrt.CopyArrays(%a#0, %b, %a#2) : ({_A}, {_A}, {_A}) -> ({_B}, {_B}, {_B})
    %c, %cc = ifrt.Call @c::@main(%t#0, %t#1) on devices [2, 3] : ({_B}, {_B}) -> {_B}
    %u, %cu = ifrt.CopyArrays(%c) : ({_B}) -> {_A}
    return %c, %t#2, %t#1, %u : {_B}, {_B}, {_B}, {_A}
"""
# Each producer's inputs in a copy of their own, right after it and pinned to it, and every use of the merged copy's
# outputs renamed to the split copies' (#0 and #2 to the first one's #0 and #1, #1 to the second one).
_PINNED = f"""    %a:3, %ca = ifrt.Call @a::@main(%arg0) on devices [0, 1] : ({_A}) -> ({_A}, {_A}, {_A})
    %t_pin0:2, %ct_pin0 = ifrt.CopyArrays(%a#0, %a#2) after %ca : ({_A}, {_A}) -> ({_B}, {_B})
    %b, %cb = ifrt.Call @b::@main(%arg0) after %ca on devices [0, 1] : ({_A}) -> {_A}
    %t_pin1, %ct_pin1 = ifrt.CopyArrays(%b) after %cb : ({_A}) -> {_B}
    %c, %cc = ifrt.Call @c::@main(%t_pin0#0, %t_pin1) on devices [2, 3] : ({_B}, {_B}) -> {_B}
    %u, %cu = ifrt.CopyArrays(%c) after %cc : ({_B}) -> {_A}
    return %c, %t_pin0#1, %t_pin1, %u : {_B}, {_B}, {_B}, {_A}
"""


class _TextModule:
  """Stands in for the IFRT IR module: its text, parsed back as it is."""

  context = None

  def __init__(self, text):
    self.text = text

  def __str__(self):
    return self.text

  @classmethod
  def parse(cls, text, context=None):
    del context
    return cls(text)


@dataclasses.dataclass(frozen=True)
class _PartitioningResult:
  ifrt_ir_module: Any


class CompileTopologyTest(unittest.TestCase):
  """--compile_topology's AOT devices: a single-chip topology resolves, and a bigger one gets its hosts of 2x2 chips
  (bounds of 2x2x1 chips, once hardcoded, refused v6e:1x1)."""

  def test_single_chip_and_multi_host_topologies(self):
    from maxtext.experimental.mpmd.partir import train_compile as compile_lib  # pylint: disable=import-outside-toplevel

    try:
      two_hosts = compile_lib.resolve_compile_devices("v6e:2x4")
    except (RuntimeError, ValueError) as error:  # no libtpu here, so no AOT topologies
      raise unittest.SkipTest(f"needs libtpu's AOT topologies: {error}") from error
    self.assertEqual((len(two_hosts), len({d.process_index for d in two_hosts})), (8, 2))
    self.assertEqual(len(compile_lib.resolve_compile_devices("v6e:1x1")), 1)  # outside the try: a refusal fails


class PinTransfersTest(unittest.TestCase):
  """pin_ifrt_transfers_to_producers on a synthetic program: no Shardy needed.

  With jax 0.12.0.1 and Shardy 38ab99f4, LowerToIfrt merges two producers' transfers into one CopyArrays for ZB-H1,
  the ZB-H2 schedules and GPipeBut1F1BForLastMesh (not for 1F1B or GPipe), and the rewrite splits it and renames every
  use of its outputs: a use renamed to another value of the same type would still parse, and compute something else.
  """

  def test_a_merged_copy_is_split_per_producer(self):
    lowered = types_namespace(partitioning_result=_PartitioningResult(_TextModule(_HEADER + _MERGED + _FOOTER)))
    self.assertIs(pl.pin_ifrt_transfers_to_producers(lowered), lowered)
    self.assertEqual(str(lowered.partitioning_result.ifrt_ir_module), _HEADER + _PINNED + _FOOTER)

  def test_a_program_already_pinned_is_left_alone(self):
    module = _TextModule(_HEADER + _PINNED + _FOOTER)
    lowered = types_namespace(partitioning_result=_PartitioningResult(module))
    pl.pin_ifrt_transfers_to_producers(lowered)
    self.assertIs(lowered.partitioning_result.ifrt_ir_module, module)


def types_namespace(**kwargs):
  """A mutable stand-in for MpmdLowered."""
  return type("Lowered", (), kwargs)()


def fragment_info(transpose_count, split_type=None, call_counter=0, stage=3):
  """Microbatch `call_counter`'s fragment of `stage`, as Shardy describes it to the merge rule at PP=4 with 4 layers.

  `transpose_count` is 0 for the forward and 1 for the backward; `split_type` marks B_a (KEEP_TRANSFERRED) and B_w
  (DROP_TRANSFERRED) of a split backward. The last stage's fragments also hold the output head.
  """
  names = (f"layer{stage}", "unembed") if stage == 3 else (f"layer{stage}",)
  return shardy_pipeline.FragmentInfo(
      origins=tuple(shardy_pipeline.FragmentOrigin(name, transpose_count) for name in names),
      stage_id=stage,
      call_counter=call_counter,
      split_type=split_type,
      mesh_name=f"m{stage}",
  )


@unittest.skipIf(bool(_SKIP), _SKIP)
class LastStageMergeRuleTest(unittest.TestCase):
  """pipeline._merge_last_stage_fwd_bwd on made-up fragment infos: nothing is lowered.

  A rule that also matched B_w would put the forward in two merge rules, on which Shardy aborts the whole process (a
  CHECK in rule_based_merge.cc) instead of failing a lowering test.
  """

  def test_the_forward_merges_with_b_a_not_b_w(self):
    merge = pl._merge_last_stage_fwd_bwd  # pylint: disable=protected-access
    keep = shardy_pipeline.SplitFragmentType.KEEP_TRANSFERRED
    drop = shardy_pipeline.SplitFragmentType.DROP_TRANSFERRED
    forward = fragment_info(0)
    cases = {
        "F + B_a": (forward, fragment_info(1, keep), True),
        "F + B_w": (forward, fragment_info(1, drop), False),
        "B_a + B_w": (fragment_info(1, keep), fragment_info(1, drop), False),
        "F + the whole backward (1F1B)": (forward, fragment_info(1), True),
        "F + the next microbatch's B_a": (forward, fragment_info(1, keep, call_counter=1), False),
        "F + B_a on stage 2": (fragment_info(0, stage=2), fragment_info(1, keep, stage=2), False),
    }
    context = shardy_pipeline.PipelineContext(num_meshes=4)
    for case, (f1, f2, merged) in cases.items():
      for swapped in (False, True):
        with self.subTest(case, swapped=swapped):
          self.assertEqual(merge(*((f2, f1) if swapped else (f1, f2)), context), merged)


@unittest.skipIf(bool(_SKIP), _SKIP)
class LoweringTest(unittest.TestCase):

  def test_schedule_option_and_stage_ids(self):
    for schedule, option in (
        ("ZB-H1", "ZeroBubbleH1"),
        ("ZB-H2-ZERO", "ZeroBubbleH2ZeroTxLatency"),
        ("ZB-H2-HALF", "ZeroBubbleH2HalfTxLatency"),
        ("ZB-H2-FULL", "ZeroBubbleH2FullTxLatency"),
    ):
      with self.subTest(schedule=schedule):
        plan = pl.build_plan(
            hp.Hparams(model_name="simple", num_layers=8, num_stages=4, pipeline_schedule=schedule),
            devices=cpu_devices(4),
        )
        opts = plan.mpmd_config.partitioning_options
        self.assertEqual(opts["mpmd_pipeline_schedule"], option)
        self.assertTrue(opts["mpmd_split_bwd_fragments"])
        self.assertEqual(plan.mpmd_config.name_to_stage_assignment["layer7"], 3)

  def test_1f1b_merges_the_last_stage(self):
    """The last-stage forward/backward merge rule removes one fragment per microbatch."""
    gpipe, _ = lower(pipeline_schedule="GPIPE")
    one_f_one_b, _ = lower(pipeline_schedule="1F1B")
    n_gpipe = train_compile.summarize_ifrt(gpipe.as_text(dialect="ifrt")).calls
    n_1f1b = train_compile.summarize_ifrt(one_f_one_b.as_text(dialect="ifrt")).calls
    self.assertEqual(n_gpipe - n_1f1b, 4)

  def test_pin_transfers_to_producers(self):
    lowered, run = lower(pipeline_schedule="1F1B")
    before = train_compile.summarize_ifrt(lowered.as_text(dialect="ifrt"))
    self.assertEqual(before.pinned_copies, 0)
    pl.pin_ifrt_transfers_to_producers(lowered)
    after = train_compile.summarize_ifrt(lowered.as_text(dialect="ifrt"))
    self.assertGreater(after.pinned_copies, 0)
    self.assertEqual(after.calls, before.calls)
    # The pinned module is what compile() would read.
    self.assertIn("after %", str(lowered.partitioning_result.ifrt_ir_module))
    # Every stage holds its own layers (2 per stage), embed on m0, unembed on m1.
    self.assertEqual(
        [run.plan.name_to_mesh[name] for name in ("embed", "layer1", "layer2", "unembed")], ["m0", "m0", "m1", "m1"]
    )

  def test_split_and_pinned_transfers_with_zero_bubble(self):
    """ZB-H1: LowerToIfrt merges two microbatches' stage-0 transfers; each goes after its own producer again."""
    lowered, _ = lower(pipeline_schedule="ZB-H1")
    before = train_compile.summarize_ifrt(lowered.as_text(dialect="ifrt"))
    pl.pin_ifrt_transfers_to_producers(lowered)
    text = lowered.as_text(dialect="ifrt")
    after = train_compile.summarize_ifrt(text)
    self.assertGreater(after.copies, before.copies)  # a merged copy was split
    self.assertEqual(after.pinned_copies, after.copies)
    self.assertEqual(after.calls, before.calls)

  def test_zero_bubble_splits_the_backward_fragments(self):
    """ZB-H1 / ZB-H2 at PP=4: each backward that sends an activation gradient upstream becomes two fragments.

    B_a (Shardy's split_keep_transferred) computes the transferred activation gradient; B_w (split_drop_transferred)
    computes the weight gradients, which stay on the mesh, so the schedule can run it in a bubble. The first stage
    sends nothing upstream: its backward stays whole. On the last stage the forward merges with B_a, as 1F1B's does
    with the whole backward.

    Each schedule keeps its own order: before stage s's first backward, ZB-H1 runs 1F1B's P - s forwards, and ZB-H2
    runs 2(P - s) - 1, plus 2(P - s - 1) times a transfer's share of a stage's compute: 0, 1/2 or 1 for ZERO, HALF and
    FULL (Shardy's pipeline_schedule.cc); at most the 4 microbatches.
    """
    gpipe = fragments(lower(pipeline_schedule="GPIPE", **_PP4)[0])
    self.assertEqual([len(gpipe[mesh]) for mesh in ("m0", "m1", "m2", "m3")], [8, 8, 8, 8])
    # The forwards before the first backward on m1 and m2.
    expected_leading_forwards = {"ZB-H1": [3, 2], "ZB-H2-ZERO": [4, 3], "ZB-H2-HALF": [4, 4], "ZB-H2-FULL": [4, 4]}
    for schedule, expected in expected_leading_forwards.items():
      with self.subTest(schedule=schedule):
        zero_bubble = fragments(lower(pipeline_schedule=schedule, **_PP4)[0])
        self.assertEqual(sorted(zero_bubble["m0"]), sorted(gpipe["m0"]))
        for mesh in ("m1", "m2", "m3"):
          b_a = [f for f in zero_bubble[mesh] if f.kind != "F" and f.transferred]
          b_w = [f for f in zero_bubble[mesh] if f.kind == "B" and not f.transferred]
          self.assertEqual([len(b_a), len(b_w)], [4, 4], zero_bubble[mesh])
          self.assertTrue(all(f.weight_dots == 0 for f in b_a), b_a)
          self.assertTrue(all(f.weight_dots > 0 and f.other_dots == 0 for f in b_w), b_w)
          # Every dot_general of GPipe's forward and backward, in exactly one fragment: nothing is recomputed.
          self.assertEqual(dot_totals(zero_bubble[mesh]), dot_totals(gpipe[mesh]))
        self.assertEqual({f.kind for f in zero_bubble["m3"]}, {"FB", "B"})
        order = {mesh: " ".join(f.kind for f in zero_bubble[mesh]) for mesh in ("m1", "m2")}
        self.assertEqual([leading_forwards(zero_bubble[mesh]) for mesh in ("m1", "m2")], expected, order)

  def test_zero_bubble_without_the_split_option_runs_the_1f1b_fragments(self):
    """The split is pipeline._make_mpmd_config's mpmd_split_bwd_fragments: without it ZB-H1 runs 1F1B's fragments."""
    one_f_one_b = fragments(lower(pipeline_schedule="1F1B", **_PP4)[0])
    unsplit = fragments(lower(pipeline_schedule="ZB-H1", split_bwd_fragments=False, **_PP4)[0])
    self.assertEqual(
        {mesh: sorted(f) for mesh, f in unsplit.items()}, {mesh: sorted(f) for mesh, f in one_f_one_b.items()}
    )

  def test_fsdp_pregather_fragments(self):
    """FSDP=2 stages pre-gather their weights in their own pre_m{s} computation."""
    lowered, _ = lower(pipeline_schedule="1F1B")
    self.assertIn("pre_m", lowered.as_text(dialect="mpmd"))

  def test_deepseek3_tiny_lowers_to_ifrt_ir(self):
    """train_compile's CPU path on an MoE model with the deferred expert-gradient reduce-scatter."""
    hparams = hp.Hparams(
        model_name="deepseek3-tiny",
        num_layers=4,
        num_stages=2,
        fsdp=2,
        num_microbatches=2,
        per_device_batch_size=2.0,
        max_target_length=32,
        emb_dim=128,
        mlp_dim=256,
        vocab_size=512,
    )
    cpu_devices(4)
    lowered, compiled, summary = train_compile.run_compile(hparams, compile_topology="cpu")
    self.assertIsNone(compiled)  # compiles only on Pathways
    self.assertEqual(set(summary.calls_per_mesh), {"m0", "m1"})
    self.assertGreater(summary.copies, 0)
    self.assertGreater(summary.pinned_copies, 0)
    self.assertIn("post_m1", lowered.as_text(dialect="mpmd"))

  def test_deepseek_hyper_connections_cross_the_stage_boundary(self):
    """With mHC the activations between the stages carry the 4 residual streams: [rows, seq, streams, emb]."""
    hparams = hp.Hparams(
        model_name="deepseek3-tiny",
        num_layers=4,
        num_stages=2,
        fsdp=2,
        num_microbatches=2,
        per_device_batch_size=2.0,
        max_target_length=32,
        emb_dim=128,
        mlp_dim=256,
        vocab_size=512,
        maxtext_overrides="mhc_expansion_rate=4",
    )
    cpu_devices(4)
    lowered, _, summary = train_compile.run_compile(hparams, compile_topology="cpu")
    self.assertEqual(set(summary.calls_per_mesh), {"m0", "m1"})
    copies = [line for line in lowered.as_text(dialect="ifrt").splitlines() if "ifrt.CopyArrays(" in line]
    # [microbatch rows (2 on 4 devices, 4 on 8), 32 positions, 4 streams, 128]
    self.assertTrue([line for line in copies if re.search(r"tensor<\d+x32x4x128xbf16>", line)], copies)

  def test_train_compile_refuses_a_microbatch_the_stage_cannot_split(self):
    cpu_devices(4)
    hparams = hp.Hparams(model_name="simple", num_layers=4, num_stages=2, num_microbatches=4, per_device_batch_size=2.0)
    with self.assertRaisesRegex(ValueError, r"sequences per microbatch, which must be a multiple of the \d+ devices"):
      train_compile.run_compile(hparams, compile_topology="cpu")


class ExplicitPlanTest(unittest.TestCase):
  """pipeline.build_plan under --shard_mode=explicit: nothing is lowered, no Shardy needed."""

  def test_every_stage_mesh_is_explicit(self):
    """The stage meshes, the mesh the model is built on and the one shardings resolve against: Explicit axes under
    explicit, as for a batch-split plan's data x fsdp x expert meshes; Auto ones under auto."""
    devices = cpu_devices(4)
    for model_name, changes in (("simple", {}), ("deepseek3-tiny", {"batch_split": True})):
      for shard_mode, explicit in (("auto", False), ("explicit", True)):
        with self.subTest(model_name=model_name, shard_mode=shard_mode):
          hparams = hp.Hparams(model_name=model_name, num_layers=4, num_stages=2, shard_mode=shard_mode, **changes)
          plan = pl.build_plan(hparams, devices=devices)
          self.assertEqual(len(plan.topology.meshes), 2)
          meshes = [*plan.topology.meshes.values(), plan.layer_mesh, plan.sharding_mesh]
          self.assertEqual([mesh_utils.is_explicit_mesh(mesh) for mesh in meshes], [explicit] * 4)
          self.assertEqual(mesh_utils.is_batch_split_mesh(plan.layer_mesh), "batch_split" in changes)

  def test_refuses_deepseek_with_explicit_tensor_parallelism(self):
    """MaxText's DeepSeek layer does not trace under explicit sharding with a tensor axis: --fsdp=1 on a stage of 2
    devices leaves one of 2. Under auto, for llama3.1-8b, or with --fsdp x --expert filling the stage, the plan builds."""
    devices = cpu_devices(4)
    tensor = {"num_layers": 4, "num_stages": 2, "fsdp": 1}
    with self.assertRaisesRegex(
        ValueError,
        r"^--shard_mode=explicit with tensor parallelism \(2 devices of a stage left for the tensor axis by --fsdp x"
        r" --expert\): MaxText's DeepSeek layer does not trace",
    ):
      pl.build_plan(hp.Hparams(model_name="deepseek3-tiny", shard_mode="explicit", **tensor), devices=devices)
    for model_name, shard_mode in (("deepseek3-tiny", "auto"), ("llama3.1-8b", "explicit")):
      with self.subTest(model_name=model_name, shard_mode=shard_mode):
        plan = pl.build_plan(hp.Hparams(model_name=model_name, shard_mode=shard_mode, **tensor), devices=devices)
        self.assertEqual((plan.topology.tensor_size, plan.topology.axis_names), (2, ("tensor",)))
        self.assertIs(mesh_utils.is_explicit_mesh(plan.layer_mesh), shard_mode == "explicit")
    for fsdp, expert in ((-1, 1), (1, 2)):
      with self.subTest(fsdp=fsdp, expert=expert):
        hparams = hp.Hparams(
            model_name="deepseek3-tiny", num_layers=4, num_stages=2, fsdp=fsdp, expert=expert, shard_mode="explicit"
        )
        self.assertEqual(pl.build_plan(hparams, devices=devices).topology.tensor_size, 1)


@unittest.skipIf(bool(_SKIP), _SKIP)
class ExplicitLoweringTest(unittest.TestCase):
  """Every supported kind of decoder block lowers under --shard_mode=explicit, as train_compile lowers it (Runnable.lower)
  at PP=2 on 4 CPU devices, and its lowered program carries the shardings it should in its types."""

  def assert_pregathers_typed(self, stablehlo):
    """Each stage's pre-gather types every parameter it gathers with the parameter's in_sharding."""
    pregathers = pregather_types(stablehlo)
    self.assertEqual(sorted(pregathers), ["pre_m0", "pre_m1"])
    for name, params in pregathers.items():
      self.assertTrue(params, name)
      self.assertEqual([typed for _, _, typed in params], [in_sharding for _, in_sharding, _ in params], name)
      self.assertNotIn(None, [in_sharding for _, in_sharding, _ in params], name)
      # FSDP-sharded at rest: the pre-gather gathers something.
      self.assertTrue([in_sharding for _, in_sharding, _ in params if '"' in in_sharding], name)

  def assert_microbatches_cross_split(self, mpmd_text, axis, *, streams=None):
    """Each microbatch's activations and their gradients ([rows, positions, (streams,) emb]) cross the stage boundary
    split over the stage's `axis`."""
    shape = [_ROWS, _POSITIONS, *([streams] if streams else []), _EXPLICIT_SMALL["emb_dim"]]
    transfers = [
        (source, destination, sharding)
        for source, dims, sharding, destination in _TRANSFER_TYPE_RE.findall(mpmd_text)
        if dims == "x".join(map(str, shape))
    ]
    split = "[" + ", ".join([f'{{"{axis}"}}'] + ["{}"] * (len(shape) - 1)) + "]"
    self.assertEqual(sorted(transfers), [("m0", "m1", split)] * 2 + [("m1", "m0", split)] * 2)

  def assert_lowers(self, model_name):
    """Lowers `model_name` (lower_with_runner) under explicit sharding and checks what every block's program shares.

    Returns:
      The lowered program's StableHLO and MPMD texts, and its runnable.
    """
    lowered, run = lower_with_runner(model_name)
    self.assertTrue(mesh_utils.is_explicit_mesh(run.plan.layer_mesh))
    self.assertEqual(set(train_compile.summarize_ifrt(lowered.as_text(dialect="ifrt")).calls_per_mesh), {"m0", "m1"})
    stablehlo, mpmd_text = lowered.as_text(dialect="stablehlo"), lowered.as_text(dialect="mpmd")
    self.assert_pregathers_typed(stablehlo)
    return stablehlo, mpmd_text, run

  def assert_experts_stay_split(self, stablehlo, cfg):
    """Every type the program gives the routed experts' weights splits their expert dimension over expert: no
    microbatch gathers them, as expert parallelism needs."""
    shapes = {f"{cfg.num_experts}x{cfg.emb_dim}x{cfg.moe_mlp_dim}", f"{cfg.num_experts}x{cfg.moe_mlp_dim}x{cfg.emb_dim}"}
    types = collections.Counter(sharding for _, sharding, dims, _ in _CONSTRAINT_RE.findall(stablehlo) if dims in shapes)
    self.assertTrue(types)
    self.assertEqual(set(types), {'[{"expert"}, {}, {}]'})

  def test_simple(self):
    """The simple block's program; its activations are test_no_block_replicates_its_microbatch_over_the_stage's."""
    self.assert_lowers("simple")

  def test_llama(self):
    """Its microbatches cross the stage boundary split over fsdp, and every activation's type splits their rows."""
    stablehlo, mpmd_text, _ = self.assert_lowers("llama3.1-8b")
    self.assert_microbatches_cross_split(mpmd_text, "fsdp")
    activations = activation_types(stablehlo)
    self.assertTrue(activations)
    self.assertEqual({t: n for t, n in activations.items() if not t.startswith('[{"fsdp"}')}, {})

  def test_deepseek_with_expert_parallelism(self):
    """Its 3 dense layers and its MoE layer at --expert=2: microbatches cross split over expert, experts stay split."""
    stablehlo, mpmd_text, run = self.assert_lowers("deepseek3-tiny")
    self.assert_microbatches_cross_split(mpmd_text, "expert")
    self.assert_experts_stay_split(stablehlo, run.maxtext_config)

  def test_mixtral_with_expert_parallelism(self):
    """Its MoE layers at --expert=2: microbatches cross the stage boundary split over expert, experts stay split."""
    stablehlo, mpmd_text, run = self.assert_lowers("mixtral-8x7b")
    self.assert_microbatches_cross_split(mpmd_text, "expert")
    self.assert_experts_stay_split(stablehlo, run.maxtext_config)

  def test_deepseek_with_hyper_connections_gathered_in_the_unit(self):
    """DeepSeek's mHC under explicit sharding with nothing pre-gathered, as a model past the pre-gather budget runs:
    each unit gathers its FSDP-sharded kernels itself (models._cast_sharded_layer_params), which MaxText's mHC branch
    needs, as it does not resolve a dot against a kernel still split over fsdp. The 4 residual streams of each
    microbatch cross the stage boundary split over fsdp."""
    hparams = hp.Hparams(
        model_name="deepseek3-tiny",
        shard_mode="explicit",
        fsdp=2,
        maxtext_overrides=("mhc_expansion_rate=4",),
        **_EXPLICIT_SMALL,
    )
    with mock.patch.object(models, "_MAX_UNIT_PREGATHER_BYTES", 1):
      lowered, _ = lower_with_runner_uncached(hparams)
    self.assertNotIn('mpmd.named_computation<"pre_m', lowered.as_text(dialect="stablehlo"))
    self.assert_microbatches_cross_split(lowered.as_text(dialect="mpmd"), "fsdp", streams=4)

  def test_lower_types_its_arguments_with_their_in_shardings(self):
    """mpmd.jit types its trace from each argument's own sharding, not from in_shardings: Runnable.lower lowers on
    shapes that carry in_shardings, without which the explicit lowering fails, or leaves the parameters' at-rest
    layout out of their types (the pre-gather then casts them after gathering them). Under auto nothing is typed."""
    lowered, run = lower_with_runner("llama3.1-8b")
    self.assert_pregathers_typed(lowered.as_text(dialect="stablehlo"))
    auto, _ = lower_with_runner("llama3.1-8b", shard_mode="auto")
    for name, params in pregather_types(auto.as_text(dialect="stablehlo")).items():
      self.assertEqual({typed for _, _, typed in params}, {None}, name)
    # As Runnable.lower without the shapes: the arguments themselves, under the stage mesh.
    try:
      with jax.set_mesh(run.plan.layer_mesh):
        untyped = mpmd.jit(
            run.train_step,
            mpmd_config=run.plan.mpmd_config,
            in_shardings=run.in_shardings,
            out_shardings=run.out_shardings,
            donate_argnums=(0,),
        ).lower(run.state, run.batch)
    except Exception as error:  # pylint: disable=broad-exception-caught
      self.assertEqual(type(error).__name__, "ShardingTypeError", repr(error))  # jax._src.core's: no public name
    else:
      untyped_pregathers = pregather_types(untyped.as_text(dialect="stablehlo"))
      self.assertEqual(sorted(untyped_pregathers), ["pre_m0", "pre_m1"])
      for name, params in untyped_pregathers.items():
        self.assertNotEqual([typed for _, _, typed in params], [in_sharding for _, in_sharding, _ in params], name)

  def test_no_block_replicates_its_microbatch_over_the_stage(self):
    """As llama3.1-8b's, every activation's type splits the microbatch's rows over the stage.

    The shardings a block resolves when it is built (create_sharding: simple_layer's activation and MLP shardings, the
    out_sharding of mixtral, mistral, qwen3 and qwen3_moe, DeepSeek's dense MLP's out_sharding and
    mlp_intermediate_sharding) need MaxText's logical axis rules then (models.build_context): built outside them they
    came out P(), so that under explicit sharding the stage gathered the microbatch and every device computed all of
    it, and simple's activations crossed the stage boundary replicated.
    """
    replicated = {}
    for model_name in ("simple", "mistral-7b", "qwen3-8b", "deepseek3-tiny", "mixtral-8x7b", "qwen3-30b-a3b"):
      lowered, _ = lower_with_runner(model_name)
      split = f'[{{"{_EXPLICIT_MODELS[model_name][1]}"}}'
      activations = activation_types(lowered.as_text(dialect="stablehlo"))
      self.assertTrue(activations)
      unsplit = {t: n for t, n in activations.items() if not t.startswith(split)}
      if unsplit:
        replicated[model_name] = unsplit
    self.assertEqual(replicated, {})


if __name__ == "__main__":
  unittest.main()
