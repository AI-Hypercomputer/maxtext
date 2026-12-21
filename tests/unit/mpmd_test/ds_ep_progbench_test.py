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

"""ds_ep_progbench: `bench`'s timing loop, the chunk each program runs on and what it refuses, on tiny pipelines that
compile nothing; scheduled_only, every program it times run once on CPU.

    python3 -m pytest -q tests/unit/mpmd_test/ds_ep_progbench_test.py
"""

import contextlib
import functools
import importlib
import io
import math
import types
import unittest
import weakref
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.experimental.mpmd.jax import ds_ep
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp
from maxtext.experimental.mpmd.jax import ds_ep_progbench as pb
from maxtext.experimental.mpmd.jax import testing
from maxtext.experimental.mpmd.jax import transfer
from tests.unit.mpmd_test.exact_dsv3_test import compile_once

# 2 stages of fsdp 1 x ep 2 (4 devices) at tiny widths, on XLA's ops; --vv and --layers by test.
TINY = (
    "--emb 256 --heads 2 --q-lora 128 --kv-lora 128 --moe-mlp 256 --experts 8 --topk 2 --vocab 512 "
    "--seq 256 --sa-block 128 --sa-block-kv-compute 128 --gmm-impl ragged_dot --ragged-sort off "
    "--attn reference --routing topk --stages 2 --fsdp 1 --ep 2 --gbs 4 --mb 2"
).split()


def setUpModule():
  testing.require_cpu()


@functools.cache
def tiny(*more):
  """The pipeline of TINY and `more` flags (nothing is compiled)."""
  return dsp.build(dsp.make_parser().parse_args(TINY + list(more)))


@functools.cache
def zero_bubble():
  """tiny 1F1B at 2 chunks a stage with chunks 1 and 2 split, each backward its I and then its W -- a custom order
  (zbh1 / zbh2 run one chunk a stage, a middle chunk from 3 stages up: 6 devices): chunk 1's W's host the last
  chunk's reduce-scatter, chunk 0's B's chunk 2's."""
  base = tiny("--vv", "2", "--layers", "4", "--schedule", "1f1b")
  order = []
  for c, k, m in base.order:
    order += [(c, "I", m), (c, "W", m)] if k == "B" and c in (1, 2) else [(c, k, m)]
  return dsp.Pipeline(base.scfg, n_stages=2, chunks_per_stage=2, n_micro=2, global_batch=4, seq=256, schedule=order)


# The classes that run on every PR alone share one CI worker (xdist_group), and with it the cached pipelines
# (zero_bubble): a worker that enters another test module also clears jax's caches and collects garbage
# (tests/conftest.py).  EveryProgram, scheduled, is left to spread over the workers.
@pytest.mark.xdist_group(name="ds_ep_progbench_test.every_pr")
class Bench(unittest.TestCase):
  """`bench`, with a stand-in program and a tiny real one: one untimed warm-up run, then --reps timed ones, each on
  fresh copies of what the program donates -- made once the last run's are gone -- and the rest as it is."""

  def test_warmup_and_copies(self):
    made, alive = [], []  # weak references to every copy; how many were alive as each was made

    class Leaf:

      def copy(self):
        alive.append(sum(r() is not None for r in made))
        twin = Leaf()
        made.append(weakref.ref(twin))
        return twin

    donated, kept, calls = Leaf(), Leaf(), []

    class Compiled:
      args_info = ((types.SimpleNamespace(donated=True), types.SimpleNamespace(donated=False)), {})

      def memory_analysis(self):
        return None

      def __call__(self, d, k):
        calls.append((type(d), d is donated, k is kept))  # no reference to the copy: it must die with the run
        return ()

    fn = types.SimpleNamespace(lower=lambda *_: types.SimpleNamespace(compile=lambda compiler_options: Compiled()))
    with contextlib.redirect_stdout(io.StringIO()) as out:
      ms = pb.bench("t", fn, [donated, kept], "{}", 3)
    self.assertEqual(calls, [(Leaf, False, True)] * 4)  # a warm-up and 3 timed runs, kept as it is
    self.assertEqual(alive, [0] * 4)  # each run's copy made after the last one's died
    self.assertTrue(math.isfinite(ms) and "median" in out.getvalue())
    with self.assertRaisesRegex(ValueError, "reps 0"):
      pb.bench("t", fn, [donated, kept], "{}", 0)

  def test_real_donation(self):
    """A real program donating its first argument: every run takes a copy of it (its args_info), the argument
    itself stays whole for the next --opts."""
    f = jax.jit(lambda a, b: a + b, donate_argnums=0)
    a, b = jnp.ones(8), jnp.ones(8)
    with contextlib.redirect_stdout(io.StringIO()):
      pb.bench("t", f, [a, b], "{}", 2)
    self.assertFalse(a.is_deleted() or b.is_deleted())

  def test_flags(self):
    """--reps below 1 is argparse's refusal, before any pipeline is built."""
    with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
      pb.parse_args(["--reps", "0"])
    self.assertIn("--reps 0: time at least one run", err.getvalue())
    self.assertEqual(pb.parse_args(["--reps", "1"]).reps, 1)

  def test_import_leaves_jax_alone(self):
    """Importing the module (a test's) raises no PJRT run-ahead cap; `python3 -m` runs do, off CPU."""
    with mock.patch.object(transfer, "set_max_inflight") as cap:
      importlib.reload(pb)
    cap.assert_not_called()


@pytest.mark.xdist_group(name="ds_ep_progbench_test.every_pr")
@testing.needs_devices(4)
class Chunks(unittest.TestCase):
  """The chunk each --prog runs on (`pick_chunk`): its default, and a clean refusal (SystemExit) where the program
  has nothing there -- on tiny pipelines, nothing compiled."""

  def test_default_and_refusals(self):
    """4 chunks: chunk 2 for a program that hosts no collective, the first host for one that does; a chunk out of
    range, the fused last chunk's fwd / bwda / stash programs, chunk 0's split backward are refused.  2 chunks: chunk 0
    (no IndexError), no middle chunk for bwdi / bwdwa, no host for fwd_pf / bwd_rs."""
    p = tiny("--vv", "2", "--layers", "4")
    hosts = pb.host_chunks(p)
    for prog in pb.PROGS:
      with self.subTest(prog=prog):
        self.assertEqual(pb.pick_chunk(p, prog), hosts[prog][0] if prog in hosts else 2)
    for c in (4, -1):
      with self.assertRaisesRegex(SystemExit, rf"--chunk {c}: the pipeline's chunks are 0 to 3"):
        pb.pick_chunk(p, "fwd", c)
    for prog in ("fwd", "bwda", "fwd_s", "bwd_rs_s"):
      with self.assertRaisesRegex(
          SystemExit, f"--prog {prog}: chunk 3 is the last: its forward and backward are one fused program"
      ):
        pb.pick_chunk(p, prog, 3)
    with self.assertRaisesRegex(SystemExit, r"chunk 0 has no split backward \(a middle chunk's: 1 to 2\)"):
      pb.pick_chunk(p, "bwdi", 0)
    with self.assertRaisesRegex(SystemExit, r"chunk 2 hosts 0 reduce-scatter groups; hosts are \[0, 1\]"):
      pb.host_op(p, 2, 0, "bwd_rs")
    with self.assertRaisesRegex(SystemExit, r"chunk 0 hosts \d+ reduce-scatter groups"):
      pb.host_op(p, 0, -1, "bwd_rs")
    p = tiny("--vv", "1", "--layers", "2")
    for prog in ("fwd", "bwda", "update_ag", "fwd_s", "bwda_s"):
      self.assertEqual(pb.pick_chunk(p, prog), 0)
    for prog in ("bwdi", "bwdwa"):
      with self.assertRaisesRegex(
          SystemExit, f"--prog {prog}: chunk 0 has no split backward .the pipeline's 2 chunks have no middle one"
      ):
        pb.pick_chunk(p, prog)
    with self.assertRaisesRegex(SystemExit, "--prog fwd_pf: no forward carries a gather"):
      pb.pick_chunk(p, "fwd_pf")

  def test_zero_bubble_hosts(self):
    """A split chunk's W's host reduce-scatters: bwd_rs takes them, their W + R program; bwd_rs_s, a stash backward
    (a W has no stash form), defaults to a B host and refuses a W, naming the B hosts -- or, with no B host, --prog
    bwd_rs."""
    p = zero_bubble()
    self.assertEqual(p.split_chunks, [1, 2])
    hosts = pb.host_chunks(p)
    self.assertEqual((hosts["bwd_rs"], hosts["bwd_rs_s"]), ([0, 1], [0]))
    op, _, _ = pb.host_op(p, 1, 0, "bwd_rs")
    self.assertEqual([k for k, _ in op.desc], ["W", "R"])
    self.assertEqual(pb.pick_chunk(p, "bwd_rs_s"), 0)
    with self.assertRaisesRegex(
        SystemExit, r"chunk 1's reduce-scatter group 0 rides 1W0, a split backward's W.*B's host them on chunks \[0\]"
    ):
      pb.stash_host(p, 1, 0, "lite")
    only_w = {j: v for j, v in p.rs_at.items() if p.order[j][1] == "W"}
    with mock.patch.object(p, "rs_at", only_w):
      with self.assertRaisesRegex(
          SystemExit, r"every reduce-scatter rides a split backward's W \(chunks \[1\]\).*--prog bwd_rs"
      ):
        pb.pick_chunk(p, "bwd_rs_s")

  def test_stash_backward_carries_the_hosts_parts(self):
    """bwd_rs_s's program is its host's: the B in stash mode, accumulating as the host does, then what the host
    carries -- under --fsdp-scope repeat at 3 chunks a stage a gather beside the reduce-scatter (B + R + G)."""
    p = tiny("--vv", "3", "--layers", "6", "--mb", "4", "--gbs", "8")
    seen = set()
    for c in pb.host_chunks(p)["bwd_rs_s"]:
      for g in range(sum(p.order[j][0] == c for j in p.rs_at)):
        op, desc = pb.stash_host(p, c, g, "lite")
        self.assertEqual((desc[0][0], dict(desc[0][1])), ("B", dict(op.desc[0][1], stash="lite")))
        self.assertEqual(desc[1:], op.desc[1:])
        seen.add("+".join(k for k, _ in desc))
    self.assertIn("B+R+G", seen)

  def test_update_ag_mu_dtype(self):
    """update_ag's first moment is in the stage's AdamW mu dtype (as Pipeline.precompile lowers it)."""
    p = tiny("--vv", "2", "--layers", "4")
    for mu in (jnp.bfloat16, jnp.float32):
      with mock.patch.dict(p.stages[0].adam, mu_dtype=mu):
        fn, (params, opt, *_) = pb.update_ag(p, 0)
      self.assertIs(fn, p.stages[0].update_gather)
      self.assertEqual({a.dtype for a in jax.tree.leaves(opt["mu"])}, {jnp.dtype(mu)})
      self.assertEqual(jax.tree.structure(opt["mu"]), jax.tree.structure(params))


@pytest.mark.xdist_group(name="ds_ep_progbench_test.every_pr")
@testing.needs_devices(4)
class Arguments(unittest.TestCase):
  """What `program_and_args` hands a program, `materialize` returning the abstract arguments themselves and the
  chunk's forward and a split's I stood in for: nothing compiled."""

  def setUp(self):
    self.enterContext(mock.patch.object(pb, "materialize", lambda avals, key, vocab=None: avals))

  def test_stash_programs(self):
    """fwd_s and fwd_pf_s time a stash forward on random inputs: no forward runs for them, and they take their own
    arguments alone (w, x, seed, and fwd_pf_s the leaves it gathers); a stash backward takes the residuals and
    stash its chunk's stash forward makes, then the rest of its arguments."""
    p = tiny("--vv", "2", "--layers", "4")
    pd = ds_ep.pdesc
    with mock.patch.object(pb, "chunk_forward", side_effect=AssertionError("a forward ran")):
      for prog in ("fwd_s", "fwd_pf_s"):
        c = pb.pick_chunk(p, prog)
        with contextlib.redirect_stdout(io.StringIO()):
          _, fn, args_ = pb.program_and_args(p, prog, c, 0, "lite", None)
        hop, _, _ = pb.host_op(p, c, 0, "fwd_pf")
        desc = (pd("F", stash="lite"),) + (hop.desc[1:] if prog == "fwd_pf_s" else ())
        self.assertEqual(tuple(args_), p._desc_avals(c, desc))  # pylint: disable=protected-access
        if prog == "fwd_pf_s":
          self.assertIs(fn, p.progs[c].program(desc))
          self.assertEqual(len(args_[3]), len(hop.pf[1]))
    made = ("w", "x", "seed", "res", "stash")
    with mock.patch.object(pb, "chunk_forward", return_value=made) as forward:
      for prog in ("bwd_s", "bwd_rs_s"):
        c = pb.pick_chunk(p, prog)
        with contextlib.redirect_stdout(io.StringIO()):
          _, fn, args_ = pb.program_and_args(p, prog, c, 0, "lite", None)
        desc = pb.stash_host(p, c, 0, "lite")[1] if prog == "bwd_rs_s" else (pd("B", stash="lite"),)
        self.assertIs(fn, p.progs[c].program(desc))
        self.assertEqual(args_, ["w", "x", "res", "stash", *p._desc_avals(c, desc)[4:]])  # pylint: disable=protected-access
        self.assertIsNotNone(forward.call_args.args[3])  # the stash forward's

  def test_split_w_host(self):
    """bwd_rs on a split chunk's W: the crossing set and kept arguments `split_inputs` makes of the chunk's
    forward (for the W's own acc), then the rest of the W + R program's arguments."""
    p = zero_bubble()
    op, fn, av = pb.host_op(p, 1, 0, "bwd_rs")
    with (
        mock.patch.object(pb, "chunk_forward", return_value=("w", "x", "seed", "res", None)),
        mock.patch.object(pb, "split_inputs", return_value=("cross", "kept")) as split,
    ):
      label, got, args_ = pb.program_and_args(p, "bwd_rs", 1, 0, "lite", None)
    self.assertEqual((label, got), ("bwd_rs c1 g0 (1W0: W+R)", fn))
    self.assertEqual(args_, ["cross", "kept", *av[2:]])
    pr, acc, i_args = split.call_args.args
    self.assertEqual((pr, acc, i_args[:3], i_args[4]), (p.progs[1], op.acc, ["w", "x", "res"], "seed"))


@testing.needs_devices(4)
class EveryProgram(unittest.TestCase):
  """Every --prog on the tiny pipelines, its program and arguments (`program_and_args`) timed once on CPU, a test a
  family of programs: the plain ones, the stash ones, a split backward's."""

  @classmethod
  def setUpClass(cls):
    # `materialize` draws each argument leaf with a program of its own: compiled once a leaf shape, not once a leaf
    cls.enterClassContext(compile_once())

  def run_progs(self, cases, key):
    """Each (pipeline, --prog, --chunk) of `cases` runs on the arguments program_and_args makes from `key` -> the last
    case's (pipeline, chunk, arguments)."""
    last = None
    for p, prog, c in cases:
      c = pb.pick_chunk(p, prog, c)
      with self.subTest(prog=prog, C=p.C, chunk=c):
        with contextlib.redirect_stdout(io.StringIO()):
          label, fn, args_ = pb.program_and_args(p, prog, c, 0, "lite", key)
          self.assertTrue(math.isfinite(pb.bench(label, fn, args_, "{}", 1)))
      last = p, c, args_
    return last

  # PR-time cover: Bench.test_warmup_and_copies (the timing loop), Chunks (each program's chunk and descriptor) and
  # Arguments (what each takes, nothing compiled)
  @pytest.mark.filterwarnings("ignore:Some donated buffers were not usable")
  @pytest.mark.scheduled_only
  def test_runs(self):
    """Each plain program -- a forward, a backward, their gather and reduce-scatter hosts, the update -- runs on the
    arguments program_and_args makes."""
    plain = [prog for prog in pb.PROGS if prog not in pb.STASH_PROGS + ("bwdi", "bwdwa")]
    self.run_progs([(tiny("--vv", "2", "--layers", "4"), prog, None) for prog in plain], jax.random.key(0))

  # PR-time cover: Bench.test_warmup_and_copies (the timing loop), Chunks (each program's chunk and descriptor) and
  # Arguments (what each takes, nothing compiled)
  @pytest.mark.filterwarnings("ignore:Some donated buffers were not usable")
  @pytest.mark.scheduled_only
  def test_runs_stash(self):
    """Each stash program runs on the arguments program_and_args makes, and bwd_rs_s at 3 chunks a stage too."""
    cases = [(tiny("--vv", "2", "--layers", "4"), prog, None) for prog in pb.STASH_PROGS]
    cases.append((tiny("--vv", "3", "--layers", "6", "--mb", "4", "--gbs", "8"), "bwd_rs_s", None))
    self.run_progs(cases, jax.random.key(0))

  # PR-time cover: Bench.test_warmup_and_copies (the timing loop), Chunks (each program's chunk and descriptor) and
  # Arguments (what each takes, nothing compiled)
  @pytest.mark.filterwarnings("ignore:Some donated buffers were not usable")
  @pytest.mark.scheduled_only
  def test_runs_split(self):
    """A split backward's I and W run on the arguments program_and_args makes, and a split W hosting a reduce-scatter
    (zero_bubble's 1W0) on the crossing set its I makes of the random inputs -- group sizes among them -- not on
    random integers."""
    key = jax.random.key(0)
    cases = [(tiny("--vv", "2", "--layers", "4"), prog, None) for prog in ("bwdi", "bwdwa")]
    p, c, args_ = self.run_progs(cases + [(zero_bubble(), "bwd_rs", 1)], key)
    # the last case's W: its crossing set is the I's of the same inputs (bench copies what the W donates)
    op, _, _ = pb.host_op(p, c, 0, "bwd_rs")
    pr = p.progs[c]
    w, x, seed, res, _ = pb.chunk_forward(p, pr, key)
    act = p._avals(pr.ch.stage, "act")  # pylint: disable=protected-access
    dy = pb.materialize(act, key, vocab=p.scfg.model.vocab_size)
    i_prog = pr.program((ds_ep.pdesc("I", acc=pr.build_split(op.acc).i_acc),))
    _, cross = i_prog(*(jax.tree.map(lambda v: v.copy(), a) for a in (w, x, res, dy, seed)))
    self.assertEqual(op.kind, "W")
    self.assertTrue(any(jnp.issubdtype(v.dtype, jnp.integer) for v in cross))
    self.assertEqual(len(args_[0]), len(cross))
    for a, b in zip(args_[0], cross):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


if __name__ == "__main__":
  unittest.main()
