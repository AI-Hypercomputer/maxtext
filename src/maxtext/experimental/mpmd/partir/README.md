<!--
 Copyright 2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# MPMD pipeline parallelism on Shardy MPMD and Pathways (experimental)

Pipeline parallelism in which every stage is its own XLA program on its own mesh. One training step, traced from
MaxText's embedding, decoder layers and output head, is partitioned by
[Shardy MPMD](https://github.com/openxla/shardy/tree/main/shardy/integrations/python/jax/mpmd) (OSS PartIR:MPMD) into
an IFRT IR program: a fragment per stage, microbatch and pass, plus the cross-mesh transfers, in the order of the
pipeline schedule (1F1B, GPipe, ZB-H1, ZB-H2, ...). Pathways runs it, one execute per step. The program compiles only
through Pathways' IFRT proxy; a CPU host lowers it without a TPU. **Status: experimental.**

## Environment

| Component | Tested with | Note |
|---|---|---|
| MaxText | `c034bc02f` (2026-11-25) | the 2026-11 results below were measured on `4b5b24c92` (2026-11-24); the October table states its own |
| Python | 3.12 | |
| jax, jaxlib | 0.12.0.1 | pin both: the Shardy MPMD frontend must match jaxlib (next table) |
| libtpu | 0.0.51, MaxText's minimum, from the install below; 0.0.50.1 also run, with the same losses | not loaded by a Pathways client (`JAX_PLATFORMS=proxy`) or on CPU: the Pathways servers compile |
| pathwaysutils | 0.1.14 | MaxText's minimum, from the install below |
| shardy-mpmd (Shardy MPMD's frontend) | Shardy `38ab99f4` | on neither PyPI nor the jax wheels; installed below |
| Pathways server and proxy images | `20261117-jax_0.12.0.1` | builds from 2026-11-18 on reject jaxlib 0.12.0.1's IFRT IR ("Failed to parse IFRT IR module string"); plain `jax.jit` runs on them too |
| GKE launcher | xpk | or a gcluster built from cluster-toolkit's `develop`: see [GKE](#pathways-on-gke) |

| jaxlib | Shardy commit (`sdy_mpmd_versions.SHARDY_COMMITS`) | Run |
|---|---|---|
| 0.12.0.1 | `38ab99f4d252c59d491899a694fe8cbadfeccec3` | everything here from November 2026 |
| 0.12.1 | `57fffc23dfdf139b80013ad681701cee59c22f96` | not run |
| 0.11.1 | `2832731619ffb4bcc718faa4aa8054214a68c969` | the October results' implementation; MaxText now needs jax 0.12.0.1 or newer |

Install MaxText from source as its [install guide](../../../../../docs/install_maxtext.md#from-source) describes, pin
jax, and add the frontend from the installed jaxlib's Shardy commit, without dependencies (`sdy_mpmd_compat.py` warns
when pip recorded another commit):

```bash
uv pip install -e .[tpu] --resolution=lowest && install_tpu_pre_train_extra_deps
uv pip install jax==0.12.0.1 jaxlib==0.12.0.1
uv pip install --no-deps "shardy-mpmd @ git+https://github.com/openxla/shardy@38ab99f4d252c59d491899a694fe8cbadfeccec3#subdirectory=shardy/integrations/python/jax/mpmd"
```

### Pathways in docker on a TPU VM

[`local_pathways.sh`](local_pathways.sh) runs the resource manager, one worker (the VM's chips) and the IFRT proxy from
the public images `us-docker.pkg.dev/cloud-tpu-v2-images/pathways/{server,proxy_server}`, as a GKE Pathways job's pods
run them. It needs docker and a `gs://` scratch location the VM's service account can write. `--instance_type` is
`tpu7x:2x2x1` on a TPU7x VM with 4 chips (`tpu7x-8`), `tpuv6e:2x2` on a v6e-4; `--tag` picks the images;
`--xla_flags_file` (one `--key=value` a line) gives XLA / libtpu flags to all three servers. The worker holds the TPU
until `down`; it exits whenever a client disconnects and restarts, so each new client waits about 10 s.

### Pathways on GKE

Create a Pathways cluster and install Cluster Toolkit (`gcluster`) as MaxText's
[Pathways guide](../../../../../docs/run_maxtext/run_maxtext_via_pathways.md) describes, and build an image with this
MaxText tree ([Build MaxText](../../../../../docs/tutorials/build_maxtext.md)) and the `shardy-mpmd` install above.
[`launch.py`](launch.py) checks the decoder block, the stages and slices, the stage meshes, the workload name and the
microbatch split, and prints `gcluster job submit --pathways` with the cluster's `--project`, `--cluster` and
`--location` (not `gcluster job config set`, which would retarget every later `gcluster job` command), whose head pod
runs the entry point (`--submit` runs it; `--launcher=xpk` prints `xpk workload create-pathways`).

- **gcluster v1.108.0 and v1.109.0 rerun a finished Pathways job and end it `Failed`, and no release has the fix yet**
  (v1.109.0 is the newest on 2026-11-26). They give the workers `restartPolicy: Never`, and a worker exits when its
  client disconnects: when the entry point ends, even successfully, the JobSet restarts and runs it a second time. The
  fix, cluster-toolkit [PR #6739](https://github.com/GoogleCloudPlatform/cluster-toolkit/pull/6739), was merged into
  `develop` on 2026-11-25: use a gcluster built from `develop`, or `--launcher=xpk`. The launcher logs this warning.
- `--xla_flags_file` and `--extra_xla_flags=key=value` go to the proxy, which compiles the TPU programs, and to the
  resource manager and the workers (gcluster's `--pathways-{proxy,server,worker}-args`, xpk's
  `--custom-pathways-{proxy-server,server,worker}-args`).
- `--pathways_tag` (default `20261117-jax_0.12.0.1`) must match the image's jax. `--module=parity` or
  `--module=train_compile` run the other entry points; arguments after `--` go to the entry point.

## Quick start

```bash
# CPU only: lower one step on 8 fake devices and write /tmp/pp4.{stablehlo,mpmd,ifrt}.mlir.
JAX_PLATFORMS=cpu python3 -m maxtext.experimental.mpmd.partir.train_compile --pp=4 --num_microbatches=4 \
  --per_device_batch_size=4 --model_name=deepseek3-tiny --pipeline_schedule=1F1B --ir_dump_path=/tmp/pp4

# A TPU VM: train, check MPMD against one SPMD program, and log each compiled fragment's memory and cost.
bash src/maxtext/experimental/mpmd/partir/local_pathways.sh up --gcs_scratch_location=gs://<bucket>/pathways \
  --instance_type=tpu7x:2x2x1
export JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000
python3 -m maxtext.experimental.mpmd.partir.train --pp=4 --num_microbatches=4 --per_device_batch_size=4 \
  --model_name=simple
python3 -m maxtext.experimental.mpmd.partir.parity --pp=4 --num_microbatches=4 --per_device_batch_size=4 \
  --model_name=simple --steps=3 --maxtext_overrides=dtype=float32
python3 -m maxtext.experimental.mpmd.partir.train_compile --compile_topology=local --pp=4 --num_microbatches=4 \
  --per_device_batch_size=4 --model_name=deepseek3-tiny
bash src/maxtext/experimental/mpmd/partir/local_pathways.sh down

# GKE, 2 x tpu7x-4x4x4: the llama3.1-8b PP=4 run of the results. Prints the xpk command; --submit runs it.
python3 -m maxtext.experimental.mpmd.partir.launch --cluster=<cluster> --project=<project> --zone=<zone> \
  --docker_image=<image> --pathways_gcs_location=gs://<bucket>/pathways --device_type=tpu7x-4x4x4 --num_slices=2 \
  --workload=mpmd-llama-pp4 --pp=4 --num_microbatches=4 --per_device_batch_size=4 --model_name=llama3.1-8b \
  --max_target_length=1024 --learning_rate=1e-5 --warmup_steps=10 --steps=20 --launcher=xpk
# The same model and tokens a step on MaxText's own SPMD pipeline: prints its settings and trainer command.
python3 -m maxtext.experimental.mpmd.partir.spmd_baseline --device_type=tpu7x-4x4x4 --num_slices=2 --pp=4 \
  --num_microbatches=4 --per_device_batch_size=4 --model_name=llama3.1-8b --max_target_length=1024 \
  --learning_rate=1e-5 --warmup_steps=10 --steps=20
```

`train` logs one `MPMD_RESULT {json}` line (`--result_json` writes it), stops with exit 1 at a NaN loss, and traces
with `--enable_profile --profile_dir=gs://...`. Each stage's devices run FSDP unless `--fsdp` and `--expert` say
otherwise. `spmd_baseline` also prints pure FSDP (`--pure_fsdp`) and, with `--cluster`, the job. Decoder blocks:
`simple_mlp` (`--model_name=simple`), `llama2`, `mistral`, `mixtral`, `qwen3`, `qwen3_moe`, `deepseek` (e.g.
llama3.1-8b, mistral-7b, mixtral-8x7b, qwen3-8b, qwen3-30b-a3b, deepseek2-16b, deepseek3-tiny; qwen3-235b-a22b with
`--maxtext_overrides=load_balance_loss_weight=0`). `--num_layers` defaults to 8 for every model; named models keep
their dimensions, while `simple` and deepseek3-tiny take `--emb_dim`, `--mlp_dim` and `--vocab_size` (512, 2048,
16384).

## Schedules

`--pipeline_schedule` is `1F1B` by default, or `GPipe`, `GPipeBut1F1BForLastMesh`, or a zero-bubble schedule
([Qi et al.](https://arxiv.org/abs/2401.10241)): `ZB-H1`, or `ZB-H2` (`ZB-H2-ZERO`; `ZB-H2-HALF` and `ZB-H2-FULL`
assume a transfer takes half or all of a stage's compute, and start more forwards early). For the zero-bubble
schedules the port sets Shardy's `mpmd_split_bwd_fragments`: each backward fragment that sends an activation gradient
upstream becomes B_a, which computes that gradient, and B_w, which computes the weight gradients and runs where the
stage would otherwise wait. The first stage's backward stays whole (it sends nothing upstream); the last stage runs
B_a merged with its forward, as 1F1B's last stage runs the whole backward; MaxText's MoE layers compute the routed
experts' weight gradients in B_a. ZB-H1 runs as many forwards ahead as 1F1B and also holds B_w's inputs until B_w
runs; ZB-H2 runs up to 2(P - s) - 1 forwards ahead on stage s (1F1B: P - s) to also fill the warm-up, 1.75 times
1F1B's activations on the first of 4 stages. `train_compile --ir_dump_path` shows the fragments; `pipeline_test.py`
checks the split and how many forwards each zero-bubble schedule runs ahead.

## Batch-split schedule

`--batch_split` (DeepSeek only) runs each MoE layer with MaxText's batch-split schedule (`use_batch_split_schedule`,
`batch_split_factor=2`): MaxText's own `deepseek_batchsplit.batch_split_layer` (with the changes listed below) splits
the layer's microbatch in two and overlaps one half's expert dispatch and combine with the other half's compute, with a
hand-written VJP that all-gathers the weights, reduce-scatters their gradients and saves its own residuals. The
embedding, the dense layers and the output head run as before. [`batch_split.py`](batch_split.py) adapts a stage to it:

- MaxText wrote the schedule for `shard_mode=explicit` and a `data x fsdp x expert` mesh
  (`deepseek3-671b-batchsplit.yml`). A batch-split stage mesh is `data x fsdp x expert`, `data` of size 1 and size-1
  axes kept. Under `--shard_mode=auto` each MoE layer's named computation calls the layer through
  `jax.sharding.explicit_axes`, so the layer runs with Explicit axes inside an otherwise auto-sharded step; under
  `--shard_mode=explicit` ([Explicit sharding](#explicit-sharding)) it calls the layer directly.
- A batch-split layer's weights are FSDP-sharded over `fsdp` alone, replicated over `expert` (routed experts:
  `expert` x `fsdp`), the layout the schedule gathers from, so entering the layer moves no weights; the other units
  keep their layout. The MPMD port neither pre-gathers nor checkpoints (`--remat`) these layers: the schedule gathers
  the weights in each microbatch's forward and again in its backward (`regather_weights_in_bwd`, so that no gathered
  copy waits for a backward), and keeps its own residuals.
- MaxText's layer covers DeepSeek-V3's MoE layer: MLA with a query LoRA, sigmoid routing with a bias and node-limited
  routing (set `--maxtext_overrides=n_routing_groups=...` and `topk_routing_group=...`: deepseek3-tiny leaves them off),
  SiLU experts, a shared expert, no token dropping, and none of the settings MaxText's layers read but it does not
  (`float32_gate_logits`, `attn_logits_soft_cap`, `mlp_activations_limit`, other YaRN variants). `config.py` refuses
  other settings, naming them, and `hparams.py` the dispatch flags (`--moe_dispatch`, `--ragged_buffer_factor`,
  `--num_moe_token_chunks`), which the layer does not read.
- Its routed experts' matmuls run on Megablox (`batch_split_use_megablox`, with the MoE tile sizes `wi_tile_*` and
  `wo_tile_*`). Left to itself the layer uses `jax.lax.ragged_dot`, and Shardy MPMD's import pipeline legalizes CHLO
  before partitioning (`ChloLegalizeToStablehloPass`), which expands every `chlo.ragged_dot` into a dense matmul of
  every routed row with every expert of the shard (G times the useful FLOPs for G experts on a device), 3.2x the step
  time in the A/B below.
- Its MoE layers compute YaRN RoPE with real arithmetic, so they keep DeepSeek's YaRN, while the dense layers get the
  `rope_type=default` Shardy MPMD needs. Against MaxText's ordinary DeepSeek MoE layer (YaRN, same weights, float32,
  `JAX_DEFAULT_MATMUL_PRECISION=highest`, every expert routed, plain `jax.jit`), its output matches to 1.1e-7 (rel.
  L2) and every gradient to 3.6e-7. Its matmuls take JAX's default precision, not MaxText's `matmul_precision`.
- Splash attention is a TPU kernel: the layer runs and lowers on TPU devices only (`train_compile
  --compile_topology=local` on Pathways, or an AOT topology such as `v6e:2x2`). A stage needs at least 2 devices (jax
  drops the unreduced sharding of the layer's weight gradients when every mesh axis has size 1, which is also why
  `parity.py`'s reference is one SPMD program over stage 0's devices rather than one device), no tensor parallelism,
  an even number of each device's rows of a microbatch, and whole stages a slice (a stage of several slices would join
  them over `fsdp` or `expert`, which the layer communicates over in every microbatch).
- Under the zero-bubble schedules the MoE block's weight-gradient matmuls stay in B_a, inside the same shard_maps as
  its activation gradients, and B_w gets their unreduced partial sums; the attention projections' and norms' weight
  gradients and every weight-gradient reduction move to B_w. MaxText's own SPMD pipeline has no
  batch-split schedule, so `spmd_baseline` runs the MoE layers unsplit and says so.
- Changes to `deepseek_batchsplit.py`: Shardy MPMD traces a named computation's backward apart from its forward, so
  the YaRN swap mask and the Splash kernel, which the custom VJP's functions close over, are compile-time constants
  instead of traced arrays; the YaRN frequencies are split per device as the activations are (a global reshape typed
  them differently when a device holds one row a half); and `batch_split_use_megablox` (default off, so MaxText's own
  runs keep `ragged_dot`) runs the unquantized expert matmuls on Megablox.

```bash
# A TPU VM with local_pathways.sh up: deepseek3-tiny, 1 dense and 3 MoE layers, over 2 stages (EP=2 in each).
python3 -m maxtext.experimental.mpmd.partir.train --pp=2 --expert=2 --num_microbatches=2 --per_device_batch_size=4 \
  --model_name=deepseek3-tiny --num_layers=4 --first_num_dense_layers=1 --batch_split \
  --maxtext_overrides=n_routing_groups=4 --maxtext_overrides=topk_routing_group=2
```

**Results** (one v6e-4 through `local_pathways.sh`, 2026-12-07; jax 0.12.0.1, Shardy `38ab99f4`, Pathways
`20261117-jax_0.12.0.1`). deepseek3-tiny widened to `--emb_dim=2048 --moe_mlp_dim=1024 --mlp_dim=4096
--vocab_size=16384`, 8 layers (1 dense), sequence 2048, PP=2 with 2 devices a stage, 1F1B, 4 microbatches of 4
sequences, `n_routing_groups=4`, `topk_routing_group=2`; median of 10 steps after 3 warm-up:

| Stage parallelism | Without `--batch_split` | `--batch_split` (Megablox) | `--batch_split` with `ragged_dot`, before `batch_split_use_megablox` |
|---|---|---|---|
| EP=2 | 326.3 ms | **246.5 ms** (-24%) | 795.1 ms |
| FSDP=2 | 166.4 ms | 247.8 ms (+49%) | 796.4 ms |

With expert parallelism the batch-split layer wins; with FSDP alone it loses, as the port pre-gathers the other
layers' weights once a step while the batch-split layer gathers them in each microbatch's forward and backward.
Outside MPMD (plain `jax.jit`, one MoE layer, one microbatch, forward and backward) MaxText's ordinary layer takes
13.4 ms at EP=2 and 9.7 ms at FSDP=2, the batch-split layer 10.6 and 10.4 ms. The two arms' losses differ (5.64
against 5.93 after 13 steps at EP=2): the batch-split layers keep YaRN RoPE.

**Parity** (`parity.py`, float32, `matmul_precision=highest` and `JAX_DEFAULT_MATMUL_PRECISION=highest`, every expert
routed: `topk_routing_group=4`, `num_experts_per_tok=16`; PP=2 x EP=2, 2 microbatches, 3 steps, on the v6e-4): loss
0.0 / 1e-4, step-1 gradients 1.4e-6 / 1e-2, parameters 1.0e-5 / 1e-2 (rel. L2; the worst value / its bound). With
top-8 routing the router gradients fail, as without `--batch_split`. Training also ran at FSDP=2 and with GPipe, ZB-H1
and ZB-H2.

## Explicit sharding

`--shard_mode=explicit` runs the step under MaxText's `shard_mode=explicit`: every array carries its sharding in its
type, and MaxText's layers reshard (`jax.reshard`, `out_sharding=`) where under `--shard_mode=auto` they constrain
and leave the rest to the partitioner. The default stays `auto`; the flag owns MaxText's `shard_mode` (a model config
that sets one, such as deepseek3-671b-batchsplit, follows the flag).

- The stage meshes' axes are Explicit (`mesh_utils.create_stage_meshes(explicit=True)`), and so is the SPMD
  reference's one-device mesh. Every stage mesh has the same shape and axis names, so stage 0's mesh is the one the step
  is traced under (`jax.set_mesh`), as for the logical shardings already.
- `mpmd.jit` types its trace from each argument's own sharding, not from `in_shardings`: abstract state carries none,
  and the batch sits on one device. `Runnable.lower` therefore lowers on shapes that carry `in_shardings`; untyped
  inputs met MaxText's typed activations in the transposed program, where a dot's output sharding could not be
  resolved.
- The port's own sharding steps reshard instead of constraining: the pre-gather and its gradient's reduce-scatter
  (`models._bind_pregathered`), and the loss's gradient, which takes the logits' type. The output head mirrors
  MaxText's `lm_head_weight_grad_in_kernel_order`, which explicit sharding turns on. The deferred expert-gradient
  reduce-scatter (`models.defer_fsdp_shard_map_psum`) stays off: it patches a transpose explicit sharding does not
  take as it is.
- A unit the pre-gather leaves out (its stage over the HBM budget) gathers its weights where it uses them, with the
  same reduce-scatter of their gradients (`models._cast_sharded_layer_params`), where under auto it only casts them
  and leaves the gathers to XLA. So MaxText's layers always get gathered weights: they resolve a weight still split
  over a data-parallel axis only where they give the dot an `out_sharding`, and the output head under tensor
  parallelism and DeepSeek's mHC branches do not (the dot would come out sharded over one axis twice, or contract
  over two).
- The model is built under MaxText's logical axis rules, as the step runs it (`models.build_context`). MaxText's layers
  resolve some shardings when they are built (the `out_sharding` of every block but llama2), which they pass to their
  dots and norms under explicit sharding only; built outside the rules they came out replicated, and each stage
  gathered every microbatch and computed all of it on each of its devices.
- With `--batch_split` the stage already runs with Explicit axes: the batch-split layer is called directly, on its
  weights' layout, and hands back its output in its input's type (it names the size-1 `data` axis, MaxText's layers do
  not).
- Refused: DeepSeek with tensor parallelism (`--fsdp x --expert` short of the stage). MaxText's own DeepSeek layer
  does not trace under sharding in types with a tensor axis: its RMSNorm's scale and activations come out sharded
  differently, in MaxText's own `train_compile` too. The other decoder blocks lower with it.
- Refused: the dense-matmul MoE (`sparse_matmul=false`) with expert parallelism. MaxText's `RoutedMoE.dense_matmul`
  contracts the expert-sharded weights against activations whose batch the `expert` axis shards too, and its einsum
  names `expert` on two dims of the result. With `--expert=1`, or the default `sparse_matmul`, it lowers.
- Refused: a zero-bubble schedule with `--remat` and either Llama-3.1's RoPE scaling (MaxText applies it to `llama3.1*`
  models and with `rope_type=llama3.1`), under any remat policy, or DeepSeek's layers under a policy other than `full`
  and `save_out_proj` (7 of the 9 save more than the layers' output projections). Shardy MPMD segfaults partitioning
  those programs (jaxlib 0.12.0.1, Shardy `38ab99f4`; one configuration hangs instead). Leave out any one of the four
  (explicit sharding, a zero-bubble schedule, `--remat`, the RoPE scaling or the policy) and it lowers; `simple`,
  llama2 (llama3.1-8b without its RoPE scaling), mistral, qwen3, mixtral and qwen3_moe lower under every policy (CPU,
  PP=2, ZB-H1 and ZB-H2).

```bash
python3 -m maxtext.experimental.mpmd.partir.train --pp=4 --num_microbatches=4 --per_device_batch_size=4 \
  --model_name=simple --shard_mode=explicit
```

**Checks** (2026-12-07 and 08; one v6e-4 through `local_pathways.sh`, PP=2 with 2 devices a stage; 4 layers,
sequence 512, 2 microbatches, 4 timed steps; CPU lowering on 8 devices):

- Every supported decoder block lowers under explicit sharding on CPU (`simple`, llama2, mistral, mixtral, qwen3,
  qwen3_moe, deepseek), MoE with `--expert=2`, and with `tensor=2` all but deepseek; and again with pre-gathering
  forced off (every unit gathering its own weights), with `tensor=2` too, in float32 too, and deepseek with mHC at
  FSDP=2 and EP=2. The SPMD reference step gives the same losses and parameters in both modes, bit for bit, for all
  seven.
- Schedules: GPipe, ZB-H1 and ZB-H2 train (deepseek3-tiny at EP=2, also with `--batch_split` under ZB-H1), as does
  llama3.1-8b at 1F1B with `--remat` and at ZB-H1 without it.
- On Pathways the final losses (bfloat16 training) equal `--shard_mode=auto`'s bit for bit: 4.096069 (llama3.1-8b at
  emb 512), 3.70753 (`simple`), 4.08777 (mistral-7b), 7.37944 (mixtral-8x7b, EP=2), 7.78335 (qwen3-30b-a3b, EP=2),
  6.59527 (deepseek3-tiny, EP=2), 6.76360 (deepseek3-tiny `--batch_split`, EP=2) and 6.76023 (the same at FSDP=2).
  Within bfloat16's rounding (auto, then explicit): 6.27103 and 6.27085 (qwen3-8b), 6.59262 and 6.59367
  (deepseek3-tiny, FSDP=2; parity below), 6.47043 and 6.47052 (deepseek3-tiny with mHC, `mhc_expansion_rate=4`,
  FSDP=2).
- With pre-gathering forced off (`models._MAX_UNIT_PREGATHER_BYTES = 1`), so that every unit gathers its own weights,
  explicit sharding gives the pre-gathered losses for mHC at FSDP=2 (6.47052; auto 6.46990) and for llama3.1-8b at
  FSDP=2 (4.096069; auto 4.096281), and 6.47136 for mHC at EP=2 (auto 6.47150).
- Parity (`parity.py`, float32, `matmul_precision=highest` and `JAX_DEFAULT_MATMUL_PRECISION=highest`; the worst value,
  all within their bounds): `simple` loss 9.3e-8, gradients 2.1e-7; llama loss 1.9e-7, gradients 7.0e-7;
  deepseek3-tiny with every expert routed at EP=2, loss 2.2e-7, gradients 1.2e-6, at FSDP=2 2.2e-7 and 1.3e-6, and
  with `--batch_split` (EP=2) 1.1e-7 and 1.5e-6. With pre-gathering forced off: llama at FSDP=2 1.9e-7 and 7.0e-7,
  deepseek3-tiny at EP=2 2.2e-7 and 1.5e-6, at FSDP=2 2.2e-7 and 1.6e-6.

Step times on the v6e-4 (PP=2, 2 devices a stage, 4 microbatches, median of 10 steps after 3 warm-up):

| Model | `--shard_mode=auto` | `--shard_mode=explicit` |
|---|---|---|
| llama3.1-8b, 4 layers, sequence 1024, `--remat`, FSDP=2 | 173.8 ms | 175.5 ms (+1.0%) |
| deepseek3-tiny widened as in [Batch-split schedule](#batch-split-schedule), EP=2 | 325.9 ms | 327.8 ms (+0.6%) |
| the same with `--batch_split` | 247.0 ms | 247.5 ms (+0.2%) |

The llama row is from 2026-12-07, the DeepSeek rows from 2026-12-08.

## Benchmark results

jax 0.12.0.1, Shardy `38ab99f4`, Pathways `20261117-jax_0.12.0.1`, synthetic data, 1F1B, 4 microbatches,
`--per_device_batch_size=4`, FSDP over each stage; median step time of the timed steps; measured on 2026-11-25. The
quick-start commands reran on 2026-11-26, on MaxText `4b5b24c92` and `c034bc02f`, with the same losses and parity
figures, bit for bit.

**One TPU7x VM** (tpu7x-8: 4 chips, 8 devices; Pathways in docker), PP=4 x FSDP=2, 2 warm-up steps:

| Model (8 layers) | Sequence | Timed steps | Step time | TFLOP/s/device | Loss, first to last step |
|---|---|---|---|---|---|
| `simple` | 512 | 8 | 7.11 ms | (toy) | 10.217 to 2.772 |
| deepseek3-tiny | 512 | 8 | 17.72 ms | (toy) | 10.200 to 2.919 |
| deepseek3-tiny with mHC (`mhc_expansion_rate=4`) | 512 | 8 | 36.88 ms | (toy) | 10.190 to 2.718 |
| llama3.1-8b, `--learning_rate=1e-5` | 1024 | 10 | 70.19 ms | 201.7 | 12.27 to 0.27 |

Through the proxy, tiny models' step times follow the host's load: `simple` and deepseek3-tiny reran at 8.07 and
15.06 ms on 2026-11-26, and the mHC program took 45.0 ms at a load average of 65 to 135.

**2 x tpu7x-4x4x4** (256 devices; one xpk-rendered Pathways JobSet whose head ran `train.run_training` for the four
runs in one client session, not through `launch.py`), 10 warm-up and 20 timed steps, no stage straddling a slice:

| Model (8 layers) | Stages | Devices a stage | Tokens a step | Step time | TFLOP/s/device |
|---|---|---|---|---|---|
| llama3.1-8b, sequence 1024, `--learning_rate=1e-5` | PP=4, 2 a slice | 64 | 262,144 | 159.0 ms | 89.0 |
| llama3.1-8b, sequence 1024, `--learning_rate=1e-5` | PP=2, 1 a slice | 128 | 524,288 | 231.8 ms | 122.1 |
| deepseek3-tiny, sequence 512 | PP=4, 2 a slice | 64 | 131,072 | 49.9 ms | (toy) |
| deepseek3-tiny, sequence 512 | PP=2, 1 a slice | 128 | 262,144 | 44.3 ms | (toy) |

deepseek3-tiny took about 0.3 s a step until it settled by its 14th step. No MaxText SPMD step time was measured.

**2 x tpu7x-2x2x4** (64 devices, 2026-12-02; one run per variant with identical 31-flag TPU7x SparseCore and
layer-scheduler XLA flags on Pathways `20261117-jax_0.12.0.1`, 10 warm-up and 20 timed steps, no stage straddling a
slice): `deepseek3-671b` cut to 20 layers (`--first_num_dense_layers=1`), PP=2 x FSDP=4 x EP=8, 8 microbatches,
`--per_device_batch_size=8`, sequence 4096 (1,048,576 tokens/step), `--remat`,
`--moe_dispatch=ring_of_experts --ragged_buffer_factor=2`, `--learning_rate=1e-5`, `weight_dtype=bfloat16` (per-stage
unsharded `bfloat16` gather footprint: 29.3 / 31.3 GiB baseline; 30.3 / 32.3 GiB with sharded MLA LoRA — both above the
24 GiB deferred-grad cap; with the params, AdamW mu / nu and gradients beside them, 54.8 / 59.3 GiB, inside the
64 GiB static pre-gather budget, which pre-gathers the same stages as the 56 GiB weight-only budget these runs had):

| Variant | Compile time | Median step time | TFLOP/s/device | Tokens/s/device | Loss, step 1 to 30 |
|---|---|---|---|---|---|
| Baseline (24 GiB pre-gather cap, replicated MLA LoRA) | 670.9 s | 18,470.5 ms | 76.2 | 887 | 12.267739 to 8.002320 |
| Decoupled weight pre-gather + sharded MLA LoRA | 451.4 s | 12,892.2 ms | 109.1 | 1,271 | 12.267727 to 7.929767 |

Decoupling weight-only pre-gathering (`pre_m0`, `pre_m1`, with per-microbatch 3D MoE gradient reduce-scatter) and
sharding MLA `q_lora` / `kv_lora` over `("fsdp", "expert")` (1,040 MiB to 32.5 MiB/stage for params) cuts median step
time by 30.2% (1.43x speedup) and compilation time by 32.7%. The two variants compute the same gradients in `float32`:
on a TPU7x VM, 2-layer `deepseek3-tiny` (`ragged_a2a`, 2 microbatches) matches baseline step-1 gradients within 1.24e-4
rel. L2 at FSDP=2 x EP=2 and 5.10e-8 at FSDP=4 x EP=2 (norm ratios 1.000), and on CPU at FSDP=4 (`EP=1`, 4 microbatches,
`bfloat16` activations) four-step losses match to six digits with both `float32` and `bfloat16` weights. On TPU7x with
`bfloat16` weights and activations (FSDP=2 x EP=2), the same two programs' step-1 gradients already differ by 0.9 to
11.1% per tensor (norm ratios 0.995 to 1.001), so the monotone 0.91% step-30 loss gap (one run per variant) is
attributed to `bfloat16` rounding and was not isolated further.

**Schedules** (2026-11-26): llama3.1-8b cut to 8 layers, sequence 1024, `--learning_rate=1e-5`, 8 microbatches,
`--per_device_batch_size=8`; median step time (TFLOP/s/device). On the TPU7x VM PP=4 x FSDP=2 with 3 warm-up and 20
timed steps, on 2 x tpu7x-4x4x4 as above:

| Schedule | TPU7x VM | the VM, layers 2,2,3,1 | 2 x tpu7x-4x4x4, PP=4 | PP=4, layers 2,2,3,1 | PP=2 |
|---|---|---|---|---|---|
| 1F1B | 105.6 ms (268) | 103.4 ms (274) | 243.7 ms (116) | 248.9 ms (114) | 402.7 ms (141) |
| GPipe | 124.2 ms (228) | 108.0 ms (262) | not run | not run | not run |
| ZB-H1 | 96.6 ms (293) | 88.6 ms (320) | 217.4 ms (130) | 195.9 ms (145) | 326.3 ms (174) |
| ZB-H2 | 97.2 ms (291) | 82.8 ms (342) | 212.2 ms (133) | 194.6 ms (146) | 319.4 ms (177) |
| ZB-H2-HALF | 107.2 ms (264) | 94.0 ms (301) | 249.2 ms (114) | not run | 330.5 ms (171) |
| ZB-H2-FULL | 105.7 ms (268) | 91.9 ms (308) | not run | not run | not run |

All schedules give llama the same losses (on the VM, 12.268 to 0.0235 over 23 steps). ZB-H1 and ZB-H2 save 8 to 13%
of 1F1B's step at PP=4 and 19 to 21% at PP=2. The output head, about 2.3 layers of FLOPs, makes the last stage the
slowest; with 2,2,3,1 layers (`--stage_layer_counts`) the stages are closer, and the saving grows to 14 to 22%. In a
trace of the VM, ZB-H1's B_a halves the middle stages' backward (2.0 against 4.1 ms), so each gradient reaches the
stage upstream sooner, and the last stage runs its last four B_w (14.5 ms) while the gradient drains back through the
other stages. On the VM `simple` and deepseek3-tiny run fragments of 0.1 to 0.3 ms, so their steps are bound by
dispatch and follow the host's load: the zero-bubble schedules ranged from 24% faster to 55% slower across sessions.
On 2 x tpu7x-4x4x4, deepseek3-tiny at PP=4 took 72.0 ms with 1F1B, 66.7 with ZB-H1, 55.6 with ZB-H2 and 54.6 with
ZB-H2-HALF.

**Parity** (`parity.py`, float32, PP=4 x FSDP=2, 3 steps, on the TPU7x VM; the second row on 2026-11-26): MPMD
against one unsharded SPMD program from the same parameters and data. Each cell is the worst step or tensor / its
bound, max(tolerance, 4 x the noise floor), the floor being the SPMD program with another microbatch split:

| Model and settings | Loss | Step-1 gradients (rel. L2) | Parameters (rel. L2) |
|---|---|---|---|
| `simple` (the quick start's command) | 1.7e-5 / 1e-4 | 7.4e-4 / 1.0e-2 | 1.3e-3 / 1.0e-2 |
| `simple`, `matmul_precision=highest`, `JAX_DEFAULT_MATMUL_PRECISION=highest` | 9.3e-8 / 1e-4 | 3.2e-7 / 1e-2 | 2.9e-6 / 1e-2 |
| deepseek3-tiny, every expert routed, `matmul_precision=highest` | 1.4e-4 / 1.1e-3 | 4.2e-3 / 1.1e-2 | 6.5e-3 / 2.4e-2 |
| the same with mHC (`mhc_expansion_rate=4`), floor at 8 microbatches | 3.1e-5 / 1.1e-4 | 3.3e-2 / 4.7e-2 | 8.7e-3 / 3.2e-2 |
| the second row with 8 microbatches, ZB-H1 and each ZB-H2 (2026-11-26) | 1.1e-7 / 1e-4 | 3.5e-7 / 1e-2 | 2.6e-6 / 1e-2 |
| the third row with 8 microbatches, ZB-H1 and ZB-H2, floor at 16 (2026-11-26) | 1.4e-4 / 5.5e-4 | 5.2e-3 / 1.4e-2 | 5.7e-3 / 2.2e-2 |

All passed. The zero-bubble schedules give the same numbers as each other, and as 1F1B at the same settings to two
digits; the last row's default floor, 4 unsharded microbatches of 2,048 tokens, halts the TPU in MaxText's GMM kernel
(as 2,048-token microbatches with mHC do). With top-8 routing, deepseek3-tiny fails on its router gradients only
(10.5% against 1%): near-tied expert scores round to another expert. mHC's mixing scalars have near-zero step-1
gradients that move with the microbatch split, so they pass only against a wide floor.

**October 2026, the earlier, unpublished implementation** this package was ported from (jax 0.11.1, Shardy `2832731`,
Pathways `20261013-jax_0.11.1`, an October MaxText; v5p, MFU against 459 TFLOP/s; not repeated with this package):

| Hardware | Configuration (1F1B unless noted) | Step time | TFLOP/s/device (MFU) |
|---|---|---|---|
| v5p-64 | llama3.1-8b (32 layers), PP=4 x FSDP=8, 8 microbatches of 8 x 2048 tokens; ZB-H1 | 1337 ms; 1113 ms | 142.9 (31.1%); 171.7 (37.4%) |
| v5p-32 | llama3.1-8b, PP=4 x FSDP=4, 8 microbatches of 4 x 2048: MPMD; MaxText's SPMD pipeline at the same tokens | 1351 ms; 1641 ms | 141 (30.8%); 116.4 |
| 2 x v5p-32 | the v5p-64 run with one stage boundary over DCN (one v5p-64: 1337 ms) | 1349 ms (+0.9%) | 141.6 (30.8%) |
| 4 x v5p-16 | the v5p-64 run with one stage a slice, 3 boundaries over DCN (one v5p-64: 1339 ms) | 1388 ms (+3.7%) | 137.6 (30.0%) |
| v5p-128 | llama3.1-70b (80 layers), PP=8 x FSDP=8, `--remat`, 16 microbatches of 8 x 2048 | 12.69 s | 137.2 (29.9%) |
| v5p-64 | mixtral-8x7b, PP=4 x FSDP=8, `--remat`; deepseek2-16b, 6/7/7/7 layers, `--expert=8 --ragged_buffer_factor=2` | 3258 ms; 996 ms | 98.2 (21.4%); 64.0 |

## Tests

```bash
# The package's tests are in tests/unit/mpmd_test/, beside the pure-JAX pipeline's: name them
T=tests/unit/mpmd_test
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 python3 -m pytest \
  $T/batch_split_test.py $T/benchmark_test.py $T/config_test.py $T/documented_commands_test.py $T/hparams_test.py \
  $T/launch_test.py $T/local_pathways_test.py $T/mesh_utils_test.py $T/models_test.py $T/parity_test.py \
  $T/pathways_train_test.py $T/pipeline_test.py $T/sdy_mpmd_compat_test.py $T/sdy_mpmd_versions_test.py \
  $T/spmd_baseline_test.py $T/train_step_test.py $T/train_test.py
```

Without shardy-mpmd the lowering, merge-rule and shim tests skip (they need the frontend), and the tests that need 4
devices skip below that. MaxText CI's `cpu-unit` job runs them with 4 devices, without shardy-mpmd, under the marker
`cpu_only and not post_training and not integration_test`; on a PR it also leaves out the `scheduled_only` tests (but
the ones the PR adds or changes), which its scheduled run, and a bare `pytest`, include. `pathways_train_test.py`
(`tpu_only`; two of its tests are `--batch_split`'s training and parity) trains on Pathways and skips elsewhere: run it
with shardy-mpmd and `JAX_PLATFORMS=proxy JAX_BACKEND_TARGET=grpc://127.0.0.1:29000` against `local_pathways.sh` (4
TPU devices or more). Of `--batch_split`'s MaxText-side changes, the Megablox path, `host_mask_info` and the
`batch_split_use_megablox` validations have CPU tests (`tests/unit/deepseek_batchsplit_test.py`,
`tests/unit/attention_test.py`, `tests/unit/configs_value_test.py`); `split_freqs`, the YaRN mask constant and
`regather_weights_in_bwd` run on TPU only (`pathways_train_test.py`, MaxText's own batch-split training).

## Known limitations

- **The MPMD step trains on the token cross-entropy alone**, with a constant-learning-rate `optax.adamw`
  (`--learning_rate`, default 1e-3; llama3.1-8b needs 1e-5) on synthetic data: not MaxText's optimizer, schedule or
  input pipeline. Settings that add to MaxText's model or loss are refused, each naming the override that turns it off:
  an MTP block, a sinusoidal position embedding, the MoE load-balance loss, the z-loss, routing-bias updates and the
  indexer loss.
- **Refused rather than trained as another model:** other decoder blocks, m3 models, tied embeddings (pass
  `--maxtext_overrides=logits_via_embedding=false`), learned position embeddings, hyper-connections outside `deepseek`,
  quantization, `prefetch_fsdp_weights`, the output-head variants `config._check_buildable`
  lists, and remat policies that offload to the host. YaRN RoPE (DeepSeek, Kimi) becomes real RoPE, in `spmd_baseline`
  too: Shardy MPMD asserts on its `complex64` table.
- **OSS Shardy MPMD lacks** five of its ten boolean partitioning options (jaxlib's driver ignores them), tying an
  output's layout to an input's (the state's shardings are pinned on both sides of `mpmd.jit`), `lowered.ifrt_ir_module`
  (`pipeline.pin_ifrt_transfers_to_producers` edits `lowered.partitioning_result`), AOT compilation for a TPU topology,
  serialized programs and custom schedule rules. The wrap-around and circular schedules are refused: each stage holds
  one contiguous chunk of layers.
- **Pathways:** `ifrt_ir_program_memory_stats` is unimplemented through the proxy, so `train_compile` logs each
  fragment's memory instead of the program's; a worker's out-of-memory reaches the client as a lost connection; traces
  need a `gs://` directory and about 1 s after the trace starts (`--profile_delay_s`).
- **MoE:** on 95 GiB TPU v7x/v5p, a stage pre-gathers its weights while the gathered weights, with its params, AdamW
  mu / nu and gradients beside them, take at most 64 GiB a device (54.8 / 59.3 GiB for the run above in `bfloat16`;
  79.3 / 86.3 GiB in the default `float32`, which then does not pre-gather), while deferred unsharded 3D expert gradient accumulation stays capped at 24 GiB/stage
  (larger stages reduce-scatter 3D expert gradients per microbatch). Because XLA:CPU does not implement
  `ragged-all-to-all`, CPU unit tests cover `EP > 1` sharding specs only. When deferred, expert gradients under FSDP
  are reduce-scattered once a step by patching the private
  `jax._src.shard_map._unmentioned2` (`models_test.py` fails if jax renames it); a large MoE needs
  `--ragged_buffer_factor=2`, or its routed-token buffers are sized for the worst case. Shardy MPMD legalizes CHLO
  before partitioning, which expands `jax.lax.ragged_dot` into a dense matmul over all of a shard's experts: keep
  MaxText's default Megablox GMM (`megablox=true`), not its `ragged_dot` path.
- **`--batch_split`** ([Batch-split schedule](#batch-split-schedule)): TPU only, at least 2 devices, no tensor
  parallelism and whole stages a slice. Its layers gather their weights in each microbatch's forward and backward, not
  once a step (no pre-gather), keep their activation residuals on the device from forward to backward (MaxText's
  scanned schedule offloads some to the host), and keep their MoE weight-gradient matmuls in B_a under the
  zero-bubble schedules. Its CPU tests cover the configuration, meshes, layouts and pre-gather decisions;
  `pathways_train_test.py` trains it and checks its parity on Pathways. It has run on a v6e-4 through local Pathways
  only, not on a cluster.
- **`--shard_mode=explicit`** ([Explicit sharding](#explicit-sharding)): no deferred expert-gradient
  reduce-scatter (expert gradients are reduce-scattered in each microbatch), no DeepSeek with tensor parallelism, no
  dense-matmul MoE with expert parallelism, and with a zero-bubble schedule and `--remat` no Llama-3.1 RoPE scaling and
  DeepSeek only under `--remat_policy=full` or `save_out_proj` (Shardy MPMD crashes). Its step times have been measured
  on a v6e-4 only.
- `launch.py`'s commands have not run on a cluster; shardy-mpmd is not in MaxText's requirements.
