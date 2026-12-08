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

"""Multi-controller MPMD pipeline on CPU: N local JAX processes, each one host.

`ds_ep_pipeline --distributed` runs one process per host; a process runs the
stages holding its devices and takes part in every boundary copy, in order
(transfer.CrossProcessChannel).  Here N processes on this machine stand in for
the hosts (jax.distributed over localhost, CPU cross-host copies over the
socket transfer server), and the run must match the same pipeline in ONE
process on the same devices: same plan, same losses and gradient norms, on
every process.

    JAX_PLATFORMS=cpu python3 -m pytest -q tests/unit/mpmd_test/multihost_test.py
    python3 -m tests.unit.mpmd_test.multihost_test --procs 4 --devs 4 -- --stages 4 --fsdp 4 --ep 1 ...

Each pipeline test starts 2-5 JAX processes, each with CPU devices of its own (jax.distributed over localhost):
under a minute each on a workstation, several on a small CI runner, about 20 minutes in all.  So every test
that starts processes skips unless MAXTEXT_MPMD_MULTIHOST_TESTS=1 (testing.require_multihost, called by
run_multi): MaxText's CPU CI runs many test modules in each pytest worker, and there the out-of-memory killer took
these processes.  Run them by hand; the two over four fake slices on the host relay, minutes each, also need
MAXTEXT_MPMD_SLOW_TESTS=1 (testing.slow).  test_q_tiny_gives_every_model_flag, a parse, runs on every PR.  They cover transfer.py's
cross-process channels with no model (every copy direction, bystanders, a process holding no stage, and the
build-time rejections); four hosts of one device under a stage -> process map that is not the identity, for
DeepSeek-V3 layers (TINY; with their profile in one XProf session) and the Qwen3.5 family's (Q_TINY), under
1F1B-like orders and under the zero-bubble schedules (a split backward's I and W; paced as on a TPU VM's own
client too, each process its own stages);
ds_ep_multihost.sh on two hosts, a dry run; more chunks, schedules and transports, FSDP within and across
processes, the MaxText parity inputs, a process holding no stage, processes that build different plans or lack
an input file, and the Qwen3.5 family on four fake slices over the host relay.  The children run with XLA:CPU's
YNN fusions off on jax >= 0.11.2, and with no persistent compile cache unless JAX_CACHE_DIR names one (`_env`).
The reference of the two-slice runs -- one process, --layout slices over two fake slices, native Channel
boundaries: the path a Pathways run takes -- is pathways_test.OneProcessSlices: on every PR with no decoder layer,
on the two-slice runs' own pipeline scheduled_only.
"""

from __future__ import annotations
import os
import subprocess
import sys
import pytest
from maxtext.experimental.mpmd.jax import testing

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_multihost_test")

ROOT = testing.import_root()  # the children's working directory
# fp32 master weights and lr 1e-3: one update moves the loss by ~5% (bf16
# weights at the default lr 1e-5 moved it by ~1e-3, the order of the later
# steps' tolerance), so a stage's update gone wrong shows in the next step.
TINY = (
    "--emb 256 --heads 2 --q-lora 128 --kv-lora 128 --moe-mlp 256 --experts 8 --topk 2 --vocab 512 "
    "--seq 256 --sa-block 128 --sa-block-kv-compute 128 --gmm-impl ragged_dot --ragged-sort off "
    "--attn reference --routing topk --warmup 3 --no-precompile --weight-dtype float32 --lr 1e-3"
).split()
# TINY for the Qwen3.5 family: Qwen3.8-2.4T-A95B's layers (--model; 3 Gated DeltaNet layers, then one gated
# full-attention layer, every layer MoE with a sigmoid-gated shared expert) at toy widths -- GQA 2:1, 8 GDN value
# heads a key head as in 2.4T -- with TINY's kernels, weights and learning rate.  Every shape flag is given, and
# the rotary embedding (--qwen-rope partial: 2.4T's, which --model would default anyway), so --model picks only the
# family; the tests give --layers, a multiple of the 4-layer block.
Q_TINY = (
    "--model qwen3.8-2.4t-a95b --emb 256 --heads 4 --kv-heads 2 --head-dim 64 --gdn-key-heads 2 "
    "--gdn-value-heads 16 --gdn-key-head-dim 32 --gdn-value-head-dim 32 --qwen-rope partial --moe-mlp 256 "
    "--experts 8 --topk 2 --vocab 512 --seq 256 --sa-block 128 --sa-block-kv-compute 128 --gmm-impl ragged_dot "
    "--ragged-sort off --attn reference --routing topk --warmup 3 --no-precompile --weight-dtype float32 "
    "--lr 1e-3"
).split()


# XLA:CPU's YNNPACK dot fusions, which `testing.YNN_FLAG=` (no fusion type) turns off.  jax 0.11.2's CPU backend runs
# them by default, and a bf16 matmul no longer accumulates in fp32 as on 0.11.1.  With them on, 3 of 4 runs
# of one single-process TINY pipeline had a step whose gradient norm came out ~2e3 instead of ~1.4 (jax 0.12.0.1),
# failing test_bitwise_without_stage_collectives; with them off all 4 agreed bit for bit.
def _ynn_off():
  """[f'{testing.YNN_FLAG}='] for children of a jaxlib >= 0.11.2 (this interpreter's, by testing.jaxlib_version:
  an rc or nightly of 0.11.2 is 0.11.2), else []: an older one keeps the children's flags as they were."""
  return [f"{testing.YNN_FLAG}="] if testing.jaxlib_version() >= (0, 11, 2) else []


def _env(devs, **extra):
  # MPMD_RELAY_IP: the address --transport relay's listeners publish, loopback here.  XLA_FLAGS: `devs` CPU devices
  # and, on jax >= 0.11.2, XLA:CPU's YNN fusions off (`_ynn_off`): the runs need no flag from the caller.
  env = dict(
      os.environ,
      JAX_PLATFORMS="cpu",
      XLA_FLAGS=" ".join([f"--xla_force_host_platform_device_count={devs}", *_ynn_off()]),
      PYTHONPATH=testing.child_pythonpath(__name__),
      PYTHONHASHSEED="0",
      MPMD_RELAY_IP="127.0.0.1",
  )
  env.update(extra)
  # ds_ep_pipeline's __main__ writes every program it compiles to JAX_CACHE_DIR, ~/jax_cache when that is unset: the
  # runs would fill the home directory of whoever runs the tests, and a later run could read an entry back under old
  # op names, which the cache key leaves out.  So a run caches nothing unless the caller names a cache directory (an
  # empty JAX_CACHE_DIR names none).
  if not env.get("JAX_CACHE_DIR"):
    env["JAX_ENABLE_COMPILATION_CACHE"] = "false"
  return env


def run_single(args, devs, timeout=600, env=None):
  r = subprocess.run(
      [sys.executable, "-m", "maxtext.experimental.mpmd.jax.ds_ep_pipeline", *args],
      cwd=ROOT,
      env=_env(devs, **(env or {})),
      capture_output=True,
      text=True,
      timeout=timeout,
  )
  return r.returncode, r.stdout + r.stderr
