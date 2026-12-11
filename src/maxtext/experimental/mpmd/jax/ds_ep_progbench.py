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

"""Time ONE pipeline program in isolation under different compiler options.

    python3 -m maxtext.experimental.mpmd.jax.ds_ep_progbench --prog fwd_pf --chunk 0 --group 1 \
        --opts '{}' --opts '{"xla_tpu_enable_latency_hiding_layer_scheduler": false}'

    # v6e-4 (PP2 x FSDP1 x EP2, 16 experts): a stash backward
    python3 -m maxtext.experimental.mpmd.jax.ds_ep_progbench --preset v6e --prog bwda_s --stash-policy lite

Builds the full-size Pipeline (no step compile) -- by default the 128-expert
TPU7x benchmark with the `clamped` megablox tiles (`--tiles`, ds_ep.TILES),
`--preset v6e` the v6e-4 one with the `v6e` tiles --
materializes random inputs with the exact shardings the step uses, compiles
the program once per --opts, and prints the median and min of --reps runs
for each (after one untimed warm-up run; each run takes fresh copies of the
arguments the program donates, the others as they are), and the program's
compile-time temporaries.  At the default config
chunk 0's forwards carry chunk 2's gather in 4 leaf groups (--group 0..3); a
chunk that carries none exits with the list of chunks that do.  --chunk
defaults to the first chunk hosting the program's collective, else to chunk 2
(a middle chunk at the default config; with fewer than 4 chunks the last but
one).  Unlike ds_ep_pipeline's default the default preset uses MaxText's
placement (`ep_on_chip`).  FSDP_COLL / EP_COLL (environment) pick the FSDP and
EP collectives (default auto / auto: ds_ep_pipeline's --fsdp-collectives auto
collective-permutes at every preset, and takes lax collectives where fsdp or
ep is over 2).  Used to tune the scheduling of the
programs that fold FSDP collectives in, and to measure what the schedules
assume: the stash backward's cost (`Bs`), and a split backward's I and W
(`--prog bwdi` / `bwdwa`: the zero-bubble schedules' I / W costs).  Under a
zero-bubble schedule (--schedule zbh1 / zbh2 at --vv 1 and 3 stages or more)
a split chunk's W's host its reduce-scatters: --prog bwd_rs times such a W
with what it carries, on the crossing set its I makes of the random inputs;
--prog bwd_rs_s, a stash backward, has none to time there.

Stash programs (`--stash-policy`, ds_ep.STASH_POLICIES) take the stash their
own forward produces from the random inputs, so the backward sees real
routing (group sizes), not zeros.  The inputs are random activations, and for
chunk 0 random token ids: under top-k routing identical tokens would make
every token's hidden state the same after the first layer and send them all
to the same experts.
"""

import argparse
import json
import os
import time
import warnings

from maxtext.experimental.mpmd.jax import pathways  # imports neither jax nor pathwaysutils
from maxtext.experimental.mpmd.jax import transfer  # imports jax, but no backend init

# The PJRT run-ahead cap must be raised before the TPU client exists -- when run, as ds_ep_pipeline does: importing
# the module (a test's) leaves jax's config alone.
if __name__ == "__main__" and os.environ.get("JAX_PLATFORMS", "") != "cpu" and not pathways.is_proxy():
  transfer.set_max_inflight(1024)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from maxtext.experimental.mpmd.jax import ds_ep  # noqa: E402
from maxtext.experimental.mpmd.jax import ds_ep_pipeline as dsp  # noqa: E402

# The full-size config, a TPU7x benchmark shape, and what each preset changes.
BASE = dict(
    stages=2,
    vv=2,
    mb=8,
    gbs=32,
    seq=4096,
    fsdp=2,
    ep=2,
    layers=4,
    emb=7168,
    heads=128,
    q_lora=1536,
    kv_lora=512,
    moe_mlp=2048,
    experts=128,
    topk=8,
    weight_dtype="bfloat16",
    vocab=32768,
    attn="tokamax_splash",
    sa_block=2048,
    sa_block_kv_compute=512,
    cost_estimate=5_000_000_000_000,
    tiles="clamped",
    wi_tiling=None,
    wo_tiling=None,
    rs_dtype="bfloat16",
    acc_dtype="float32",
    remat_last=False,
    schedule=None,
    layout="ep_on_chip",
    no_overlap=False,
    fsdp_collectives=os.environ.get("FSDP_COLL", "auto"),
    ep_collectives=os.environ.get("EP_COLL", "auto"),
    pf_split=4,
    rs_split=4,
    costs="",
    grad_reduce="step",
    routing="random",
    ragged_sort="auto",
)
PRESETS = {
    "default": {},
    # v6e-4: 2 stages x (fsdp 1 x ep 2), 16 experts, gbs 16 in 8 microbatches, and the
    # megablox tiles swept on v6e (ds_ep.TILES['v6e']), as the v6e baseline runs
    "v6e": dict(stages=2, fsdp=1, ep=2, experts=16, gbs=16, mb=8, layout="fsdp_on_chip", tiles="v6e"),
    # TPU7x-8: PP=4 x FSDP=2 x EP=1 over each chip's cores, the shape of a PP=4 comparison with MaxText
    # (32 experts, 8 layers, fp32 weights, top-k routing, per-microbatch reduce-scatter)
    "pp4": dict(
        stages=4,
        fsdp=2,
        ep=1,
        layers=8,
        experts=32,
        weight_dtype="float32",
        layout="snake",
        routing="topk",
        ragged_sort="off",
        grad_reduce="microbatch",
    ),
}
# (flag, type): each overrides the preset
OVERRIDES = [
    ("stages", int),
    ("vv", int),
    ("mb", int),
    ("gbs", int),
    ("seq", int),
    ("fsdp", int),
    ("ep", int),
    ("layers", int),
    ("emb", int),
    ("heads", int),
    ("q_lora", int),
    ("kv_lora", int),
    ("moe_mlp", int),
    ("experts", int),
    ("topk", int),
    ("vocab", int),
    ("sa_block", int),
    ("sa_block_kv_compute", int),
    ("layout", str),
    ("schedule", str),
    ("tiles", str),
]


def materialize(avals, key, vocab=None):
  """Random arrays with `avals`' shapes, dtypes and shardings: floats
  ~N(0, 0.02^2); integer arrays (token ids) uniform over [0, vocab), and zero
  without a `vocab`; integer scalars (seeds, counters) zero."""
  leaves, tdef = jax.tree.flatten(avals)
  out = []
  for i, a in enumerate(leaves):
    k = jax.random.fold_in(key, i)
    if jnp.issubdtype(a.dtype, jnp.integer) and vocab and a.ndim:
      f = lambda k, a=a: jax.random.randint(k, a.shape, 0, vocab, a.dtype)
    elif jnp.issubdtype(a.dtype, jnp.integer):
      f = lambda k, a=a: jnp.zeros(a.shape, a.dtype)
    else:
      f = lambda k, a=a: (0.02 * jax.random.normal(k, a.shape, jnp.float32)).astype(a.dtype)
    out.append(jax.jit(f, out_shardings=a.sharding)(k))
  return jax.tree.unflatten(tdef, out)


def bench(label, fn, args_, opts, reps):
  """Compile `fn` for `args_` under compiler options `opts` (a JSON string), run it once untimed (a warm-up) and then
  `reps` times, and print one line; returns the median in ms.  Each run takes fresh copies of the arguments the
  compiled program donates (its args_info), copied before its clock starts, and the others as they are: beside
  `args_`, which stays whole for the next --opts, at most one copy of a donated argument is alive."""
  if reps < 1:
    raise ValueError(f"reps {reps}: time at least one run")
  o = json.loads(opts)
  t0 = time.perf_counter()
  comp = fn.lower(*args_).compile(compiler_options=o or None)
  tc = time.perf_counter() - t0
  mem = comp.memory_analysis()
  tmp = f"temp {mem.temp_size_in_bytes / 2**30:6.2f} GiB" if mem is not None else ""
  leaves, tdef = jax.tree.flatten(args_)
  donated = [a.donated for a in jax.tree.leaves(comp.args_info[0], is_leaf=lambda a: hasattr(a, "donated"))]
  if len(donated) != len(leaves):  # no telling which argument is which: copy every one
    donated = [True] * len(leaves)
  ts = []
  for i in range(reps + 1):
    x = jax.tree.unflatten(tdef, [v.copy() if d else v for v, d in zip(leaves, donated)])
    jax.block_until_ready(x)
    t1 = time.perf_counter()
    out = comp(*x)
    jax.block_until_ready(out)
    if i:  # run 0 warms up
      ts.append(time.perf_counter() - t1)
    del x, out  # before the next run's copies
  ts.sort()
  med = ts[len(ts) // 2] * 1e3
  print(f"{label} {opts:80s} median {med:7.2f} ms  min {ts[0] * 1e3:7.2f}  {tmp}  (compile {tc:.0f}s)", flush=True)
  return med


def forward_host(p, j):
  """Is order[j] a forward that can host a prefetch group -- not the fused
  last chunk's (A), which under --fsdp-scope repeat hosts re-gathers too?"""
  c, k, _ = p.order[j]
  return k == "F" and c != p.C - 1


def host_op(p, c, group, prog):
  """Chunk c's `group`-th host op for --prog fwd_pf (a forward's prefetch
  group) or bwd_rs (a backward's reduce-scatter group, with whatever else
  it carries: under --fsdp-scope repeat a gather, B + R + G; under a
  zero-bubble schedule a split chunk's W's host them, W + R) -> (op, its
  program, the program's abstract arguments); SystemExit naming the chunks
  that host one."""
  if prog == "fwd_pf":
    js = sorted(j for j in p.pf if forward_host(p, j) and p.order[j][0] == c)
    what, hosts = "prefetch groups in its forwards", sorted({p.order[j][0] for j in p.pf if forward_host(p, j)})
  else:
    js = sorted(j for j in p.rs_at if p.order[j][0] == c)
    what, hosts = "reduce-scatter groups", sorted({p.order[j][0] for j in p.rs_at})
  if not 0 <= group < len(js):
    raise SystemExit(f"chunk {c} hosts {len(js)} {what}; hosts are {hosts}")
  op = p.ops()[js[group]]
  return op, p.program(op), p._desc_avals(op.c, op.desc)


def no_slices(p, j, kind):
  """The stash host programs (--prog fwd_pf_s, bwd_rs_s) carry host op j's own gather / reduce-scatter parts after a
  stash-mode F or B, and a stash-mode program has no part of slices (--fsdp-pieces time, Pipeline.piece_runs: the plan
  refuses stash modes with it): SystemExit where j's part `kind` ('G' / 'R') is one, which --prog fwd_pf / bwd_rs time
  as the plan builds it."""
  if getattr(p, "piece_runs", lambda j, kind: None)(j, kind) is not None:
    raise SystemExit(
        f"{p.op_name(j)} carries a part of slices (--fsdp-pieces time): time it with --prog "
        f"{'fwd_pf' if p.order[j][1] == 'F' else 'bwd_rs'}, which runs the plan's own program"
    )


PROGS = (
    "fwd",
    "fwd_pf",
    "bwda",
    "bwd_rs",
    "update_ag",
    "fwd_s",
    "bwd_s",
    "bwda_s",
    "fwd_pf_s",
    "bwd_rs_s",
    "bwdi",
    "bwdwa",
)
STASH_PROGS = ("fwd_s", "bwd_s", "bwda_s", "fwd_pf_s", "bwd_rs_s")


def host_chunks(p):
  """{--prog: the chunks hosting its collective} for the programs that carry one: fwd_pf (and fwd_pf_s) a forward
  carrying a gather, not the fused last chunk's; bwd_rs a gradient writer carrying a reduce-scatter, a B or a split
  chunk's W; bwd_rs_s a B (a W has no stash form)."""
  fwd = sorted({p.order[j][0] for j in p.pf if forward_host(p, j)})
  return {
      "fwd_pf": fwd,
      "fwd_pf_s": fwd,
      "bwd_rs": sorted({p.order[j][0] for j in p.rs_at}),
      "bwd_rs_s": sorted({p.order[j][0] for j in p.rs_at if p.order[j][1] == "B"}),
  }


def pick_chunk(p, prog, chunk=None):
  """--chunk `chunk` (None: the default) for --prog `prog`, checked -> the chunk; SystemExit where it has no such
  program, naming the chunks that do.  The default: the first chunk hosting the program's collective (`host_chunks`),
  else chunk 2 -- a middle chunk at the default config -- or with fewer than 4 chunks the last but one."""
  hosts = host_chunks(p)
  if prog in hosts and not hosts[prog]:
    if prog == "bwd_rs_s" and hosts["bwd_rs"]:
      raise SystemExit(
          f"--prog bwd_rs_s: every reduce-scatter rides a split backward's W (chunks {hosts['bwd_rs']}), which has "
          "no stash program: time them with --prog bwd_rs"
      )
    what = "forward carries a gather" if prog.startswith("fwd") else "backward carries another chunk's reduce-scatter"
    why = ""
    if prog.startswith("bwd") and p.scfg.grad_reduce == "microbatch":
      why = ": this preset reduce-scatters every microbatch's gradient in its own backward (time --prog bwda)"
    raise SystemExit(f"--prog {prog}: no {what} in this configuration{why}")
  c = chunk
  if c is None:
    c = hosts[prog][0] if prog in hosts else min(2, max(p.C - 2, 0))
  if not 0 <= c < p.C:
    raise SystemExit(f"--chunk {c}: the pipeline's chunks are 0 to {p.C - 1}")
  ch = p.chunks[c]
  if prog in ("bwdi", "bwdwa") and (ch.first or ch.last):
    middle = f"a middle chunk's: 1 to {p.C - 2}" if p.C > 2 else f"the pipeline's {p.C} chunks have no middle one"
    raise SystemExit(f"--prog {prog}: chunk {c} has no split backward ({middle})")
  if prog in ("fwd", "bwda") + STASH_PROGS and ch.last:
    raise SystemExit(f"--prog {prog}: chunk {c} is the last: its forward and backward are one fused program (A)")
  return c


def x_aval(p, ch):
  """Chunk ch's input: token ids for chunk 0, else activations."""
  return p._avals(ch.stage, "tok" if ch.first else "act")


def stash_set(pr, pol):
  """Chunk program set pr's stash programs of policy `pol` (ChunkPrograms.build_stash), and a line of their stash."""
  st = pr.build_stash(pol)
  print(
      f"stash {pol} c{pr.ch.index}: {len(st.avals)} arrays, {st.bytes / 2**30:.3f} GiB/device/microbatch "
      f'({", ".join(f"{b / 2**30:.3f}" for b in st.layer_bytes)} per layer)',
      flush=True,
  )
  return st


def chunk_forward(p, pr, key, st=None):
  """Random (w, x, seed) of chunk program set pr (`materialize`, from `key`), and what its forward makes of them:
  res (the layer inputs), and with `st`, a `stash_set`, the stash its stash forward keeps -> (w, x, seed, res, the
  stash or None)."""
  ch = pr.ch
  w, x, seed = materialize(
      (p._avals(ch.stage, "compute", ch), x_aval(p, ch), p._avals(ch.stage, "scalar_i")),
      key,
      vocab=p.scfg.model.vocab_size,
  )
  if st is not None:
    _, res, stash = st.fwd(w, x, seed)
    return w, x, seed, res, stash
  _, res = pr.fwd(w, x, seed)
  return w, x, seed, res, None


def split_inputs(pr, acc, i_args):
  """What a middle chunk's W (`acc`: an accumulating one) reads but the accumulator, from its I's arguments `i_args`
  (w, x, res, dy, seed) -> (the crossing set the I makes of them, the arguments of I the W reads: the arrays
  themselves).  The I runs on copies of what it donates."""
  sp = pr.build_split(acc)
  i_prog = pr.program((ds_ep.pdesc("I", acc=sp.i_acc),))
  _, cross = i_prog(*(jax.tree.map(lambda v: v.copy(), a) if i in sp.i_donate else a for i, a in enumerate(i_args)))
  return cross, sp.kept_of(i_args)


def update_ag(p, s):
  """Stage s's AdamW update with the next step's gathers folded in (StagePrograms.update_gather) -> (the program, its
  abstract arguments): the stage's parameters, AdamW state -- the first moment in the stage's mu dtype -- and
  gradients, every stage's sum of squares and the learning rate, as Pipeline.precompile lowers it."""
  A, st, chs = p._avals, p.stages[s], p.stage_chunks[s]
  params = [A(s, "storage", cc) for cc in chs]
  opt = {
      "mu": jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, st.adam["mu_dtype"], sharding=a.sharding), params),
      "nu": params,
      "count": A(s, "scalar_i"),
  }
  return st.update_gather, (params, opt, [A(s, "grads", cc) for cc in chs], [A(s, "scalar_f")] * p.S, A(s, "scalar_f"))


def stash_host(p, c, group, pol):
  """--prog bwd_rs_s: chunk c's `group`-th reduce-scatter host (`host_op`) as a stash backward -> (the op, its
  descriptor with the B in stash mode `pol` -- accumulating as the op does -- and the rest as the op carries it: the
  reduce-scatter, under --fsdp-scope repeat a gather too); SystemExit for a split backward's W, which has no stash
  form."""
  op, _, _ = host_op(p, c, group, "bwd_rs")
  (kind, kw), *rest = op.desc
  if kind != "B":
    raise SystemExit(
        f"--prog bwd_rs_s: chunk {c}'s reduce-scatter group {group} rides {p.op_name(op.j)}, a split backward's W, "
        f"which has no stash program: time it with --prog bwd_rs; B's host them on chunks {host_chunks(p)['bwd_rs_s']}"
    )
  for part in ("R", "G"):  # its reduce-scatter, and a gather it carries too
    no_slices(p, op.j, part)
  return op, (ds_ep.pdesc("B", **dict(kw, stash=pol)), *rest)


def program_and_args(p, prog, c, group, pol, key):
  """--prog `prog` on chunk c (`pick_chunk`'s), leaf group `group`, stash policy `pol` (the *_s programs) -> (a label,
  the program, its arguments): random arrays with the step's shardings (`materialize`, from `key`), but what another
  program makes where the program reads that -- a stash backward's residuals and stash its chunk's stash forward's,
  a split W's crossing set its I's (`split_inputs`)."""
  A, pd = p._avals, ds_ep.pdesc
  pr = p.progs[c]
  ch, s = pr.ch, pr.ch.stage

  def mat(avals):
    """`materialize` with this model's vocabulary for the token ids."""
    return materialize(avals, key, vocab=p.scfg.model.vocab_size)

  if prog in ("bwdi", "bwdwa"):  # W on the crossing set the I makes of the random inputs
    w, x, seed, res, _ = chunk_forward(p, pr, key)
    i_args = [w, x, res, mat(A(s, "act")), seed]
    if prog == "bwdi":  # the I the accumulating W reads
      return f"bwdi c{c}", pr.program((pd("I", acc=pr.build_split(True).i_acc),)), i_args
    cross, kept = split_inputs(pr, True, i_args)
    return f"bwdwa c{c}", pr.program((pd("W", acc=True),)), [cross, kept, mat(A(s, "gacc", ch))]
  label = f"{prog} c{c} g{group}"
  if prog == "fwd":
    return label, pr.fwd, mat((A(s, "compute", ch), x_aval(p, ch), A(s, "scalar_i")))
  if prog in ("fwd_pf", "bwd_rs"):
    op, fn, av = host_op(p, c, group, prog)
    label += f' ({p.op_name(op.j)}: {"+".join(k for k, _ in op.desc)})'
    if op.kind != "W":
      return label, fn, mat(av)
    # a split chunk's W (zero bubble): the crossing set its I makes of random inputs and the arguments of I it reads,
    # then the rest random -- its accumulator, what it reduce-scatters (and gathers)
    w, x, seed, res, _ = chunk_forward(p, pr, key)
    cross, kept = split_inputs(pr, dict(op.desc[0][1]).get("acc", False), [w, x, res, mat(A(s, "act")), seed])
    return label, fn, [cross, kept, *mat(av[2:])]
  if prog == "bwda":
    res = tuple(A(s, "act") for _ in range(pr.n_res))
    return label, pr.bwda, mat((A(s, "compute", ch), x_aval(p, ch), res, A(s, "act"), A(s, "gacc", ch), A(s, "scalar_i")))
  if prog == "update_ag":
    fn, av = update_ag(p, s)
    return label, fn, mat(av)
  # the stash programs (STASH_PROGS)
  label = f"{prog} {pol} c{c} g{group}"
  st = stash_set(pr, pol)
  if prog == "fwd_s":
    return label, st.fwd, mat((A(s, "compute", ch), x_aval(p, ch), A(s, "scalar_i")))
  if prog == "fwd_pf_s":  # the stash forward (which takes no pin) and the host's gather
    hop, _, _ = host_op(p, c, group, "fwd_pf")
    no_slices(p, hop.j, "G")
    desc = (pd("F", stash=pol), *hop.desc[1:])
    return label, pr.program(desc), mat(p._desc_avals(c, desc))
  if prog == "bwd_rs_s":
    _, desc = stash_host(p, c, group, pol)
  else:
    desc = (pd("B", stash=pol, acc=prog == "bwda_s"),)
  # a stash backward: the residuals and stash of its chunk's own stash forward, then dy, the accumulator, the seed and
  # what it reduce-scatters or gathers (p._desc_avals' order)
  w, x, seed, res, stash = chunk_forward(p, pr, key, st)
  return label, pr.program(desc), [w, x, res, stash, *mat(p._desc_avals(c, desc)[4:])]


def parse_args(argv=None):
  """The command line -> its namespace; argparse's exit for a --reps below 1."""
  ap = argparse.ArgumentParser()
  ap.add_argument(
      "--prog",
      default="fwd_pf",
      choices=PROGS,
      help="the program to time; bwdi / bwdwa are a middle chunk's split backward (the zero-bubble schedules' I and "
      "accumulating W: ds_ep.ChunkPrograms.build_split), W on the crossing set I makes of the random inputs",
  )
  ap.add_argument(
      "--chunk",
      type=int,
      default=None,
      help="default: the first chunk hosting --prog's collective, else chunk 2 (with fewer than 4 chunks the last "
      "but one)",
  )
  ap.add_argument("--group", type=int, default=0, help="which prefetch/reduce leaf group")
  ap.add_argument("--opts", action="append", default=[], help="JSON compiler options; repeatable")
  ap.add_argument("--reps", type=int, default=10, help="timed runs, after one untimed warm-up run")
  ap.add_argument("--preset", default="default", choices=sorted(PRESETS))
  ap.add_argument(
      "--stash-policy",
      default="lite",
      choices=[k for k in ds_ep.STASH_POLICIES if k != "none"],
      help="for the *_s programs",
  )
  ap.add_argument("--wi-tiling", type=int, nargs=9, default=None, help="wi_0 / wi_1 tiling (overrides --tiles)")
  ap.add_argument("--wo-tiling", type=int, nargs=9, default=None, help="wo tiling (overrides --tiles)")
  for name, typ in OVERRIDES:
    ap.add_argument("--" + name.replace("_", "-"), type=typ, default=None, help="overrides --preset")
  a = ap.parse_args(argv)
  if a.reps < 1:
    ap.error(f"--reps {a.reps}: time at least one run")
  return a


def main():
  warnings.filterwarnings("ignore")
  a = parse_args()
  cfg = dict(BASE, **PRESETS[a.preset])
  cfg.update({k: getattr(a, k) for k, _ in OVERRIDES if getattr(a, k) is not None})
  if cfg["tiles"] not in ds_ep.TILES:
    raise SystemExit(f"--tiles {cfg['tiles']!r}: want one of {sorted(ds_ep.TILES)}")
  for k in ("wi_tiling", "wo_tiling"):
    if getattr(a, k):
      cfg[k] = getattr(a, k)
  p = dsp.build(argparse.Namespace(**cfg))
  sc = p.progs[0].scfg
  print(
      f"preset {a.preset}: "
      + " ".join(f"{k}={cfg[k]}" for k, _ in OVERRIDES)
      + f" wi_tiling={sc.wi_tiling} wo_tiling={sc.wo_tiling}",
      flush=True,
  )
  c = pick_chunk(p, a.prog, a.chunk)
  label, fn, args_ = program_and_args(p, a.prog, c, a.group, a.stash_policy, jax.random.key(0))
  for o in a.opts or ["{}"]:
    bench(label, fn, args_, o, a.reps)


if __name__ == "__main__":
  main()
