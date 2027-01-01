<!--
 Copyright 2023–2027 Google LLC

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

# Generalized batch-split scheduling

Under Expert Parallelism (`ici_expert_parallelism > 1`) at small per-device batch sizes (such as
`per_device_batch_size=1` or `2`), each MoE layer issues two token collectives across the EP axes:
a token **dispatch** (`all-gather` with `use_ring_of_experts=True`, or `ragged_all_to_all` with
`use_ring_of_experts=False`) before the local expert grouped matmuls (GMMs) and a token
**combine** (`reduce-scatter` or `ragged_all_to_all`) after them. Even when FSDP weight collectives are hidden across
layers by `prefetch_fsdp_weights=True`, a single-stream layer schedule leaves these intra-layer EP
token collectives exposed on the critical path.

`enable_batch_split=True` (`enable_batch_split: false` by default) splits each device's shard of the
activation batch into two microbatches (`mb0` and `mb1`) and interleaves them across an 8-phase
pipeline inside a custom `jax.custom_vjp` scan
(`src/maxtext/layers/batch_split.py` for homogeneous additive-residual stacks and
`src/maxtext/layers/batch_split_inhomogeneous.py` for inhomogeneous composite blocks, post-MoE
transforms, and pytree carries). Each microbatch's SparseCore EP token collective is overlapped with
the other microbatch's TensorCore attention or expert compute.

Per-layer phase regions are derived automatically from each layer's own `__call__`
(`src/maxtext/layers/batch_split_auto.py`) by tracing the unit at microbatch shape, isolating its
`RoutedMoE` call as a functional boundary, and partitioning the traced jaxpr into:

- **Region A**: everything the `RoutedMoE` inputs depend on (attention, norms, router inputs);
- **Region S**: independent work reading only the MoE input and layer weights (such as a shared
  expert MLP), scheduled alongside EP combine;
- **Region P**: everything downstream of the routed output (residual add, post-norms, layer scalars,
  or hyper-connection merges).

Because the partition is derived directly from `RoutedMoE.__call__`, MoE architectures engage with
a single flag (`enable_batch_split=True`) and require no per-model batch-split adapters.

Only the batch axis is split; the sequence axis is never split. A layer stack is batch-split only when
each device's shard of the activation batch is even and at least 2 (for example
`per_device_batch_size=2` when the activation batch is sharded over every device). Otherwise the stack
runs the regular scan, and a warning names the reason.

## 8-phase interleaved schedule

Wrapping `mb0`'s next-layer attention into the end of layer *k* gives `mb1`'s token combine a
TensorCore compute phase to hide under at every layer boundary:

| Phase | Microbatch 0 (`mb0`)                          | Microbatch 1 (`mb1`)           | Overlap target                                   |
| ----- | --------------------------------------------- | ------------------------------ | ------------------------------------------------ |
| 1     | Pre-MoE norm + router metadata                | —                              | Fast TensorCore setup                            |
| 2     | **EP dispatch (`SC0`)**                       | **Attention / MLA (`TC`)**     | `mb0` dispatch hidden under `mb1` attention      |
| 3     | —                                             | Pre-MoE norm + router metadata | Fast TensorCore setup                            |
| 4     | **Routed experts (`TC`)**                     | **EP dispatch (`SC0`)**        | `mb1` dispatch hidden under `mb0` expert GMMs    |
| 5     | **EP combine (`SC0`)** + shared expert (`TC`) | **Routed experts (`TC`)**      | `mb0` combine hidden under `mb1` expert GMMs     |
| 6     | Post-MoE residual / region P                  | —                              | Fast residual / norm                             |
| 7     | **Next layer (*k*+1) Attention / MLA (`TC`)** | **EP combine (`SC0`)**         | `mb1` combine hidden under `mb0` next-layer attn |
| 8     | —                                             | Post-MoE residual / region P   | Fast residual / norm                             |

The backward pass executes the exact reverse 8-phase schedule, overlapping backward EP
`combine_bwd` (`all-gather`) and `dispatch_bwd` (`reduce-scatter`) on **SparseCore 0 (`SC0`)** with
backward attention (`splash_mha_dkv` / `dq`) and expert `dlhs` / `drhs` GMMs on TensorCore, while
cross-layer FSDP weight `all-gather` and deferred weight-gradient `reduce-scatter` run concurrently
on **SparseCore 1 (`SC1`)**.

The SparseCore placement is automatic. On chips with two SparseCores (TPU7x),
`batch_split_ep_sparse_core_id=-1` (the default) pins every intra-slice batch-split EP collective,
including narrow routing tensors, to the SparseCore that FSDP prefetch does not use (`SC0`). Set it
to `0` or `1` to override; a warning is logged if the override shares the FSDP prefetch queue. On
chips without two SparseCores (for example v5e, v5p and v6e), the EP collectives are left unpinned.
On multi-slice topologies, collectives whose axes span slices (such as `dcn_fsdp_parallelism > 1` or
cross-slice EP) are automatically left unpinned while intra-slice collectives keep their `SC0`/`SC1`
assignment.

### Key compiler and SparseCore mechanisms

| Mechanism                                              | What it does                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Automatic `RoutedMoE` jaxpr partitioning**           | Traces each scanned layer or block sub-layer at microbatch shape, splits its jaxpr into `A`, `S` (shared expert), and `P` (post-MoE) regions while preserving `remat_policy` tags and `nnx.Intermediate` aux sows (`moe_lb_loss`, `moe_bias_updates`, `moe_has_overflow`), and verifies structural composition on multi-sublayer blocks.                     |
| **Dual-SparseCore queue separation (`SC0` vs. `SC1`)** | Pins intra-slice EP token dispatch/combine collectives and their routing metadata and FP8 scales to `SC0` (see `batch_split_ep_sparse_core_id`), keeping `SC1` dedicated to intra-slice FSDP weight prefetch and gradient reductions. Cross-slice collectives (`dcn_*` axes) stay unpinned.                                                                  |
| **Compute-epoch post-scheduler overlap**               | Extends `fsdp_prefetch_overlap_transform` with `use_compute_epochs=True` for modules that contain the batch-split engine's named scope, ordering shared-queue SparseCore starts by `kCustomCall` compute phase with `done_slot` tie-breaking so collectives hoist ahead of SplashAttention and GMM kernels. Prefetch-only modules keep the default ordering. |
| **In-place microbatch weight-gradient accumulation**   | Accumulates `mb0` and `mb1` routed-expert weight gradients in place inside `gmm_v2` (`moe_accumulate_wi_dlhs=True` / `moe_3d_dlhs_partial_sum=True`) and reduces replicated router gradients asynchronously on `SC1`.                                                                                                                                        |
| **Selective `remat_policy` preservation**              | Traces per-phase forward/backward `ClosedJaxpr`s under the configured `remat_policy` (`full`, `minimal`, or `custom` device/offload checkpoints), stripping input-passthrough residuals so saved activations are not duplicated.                                                                                                                             |

## Supported model architectures

Any scanned MoE decoder stack or composite block that calls `RoutedMoE` engages automatically with
`enable_batch_split=True`—no per-model adapter methods are needed:

1. **Homogeneous MoE stacks** (additive residual runs on `batch_split.py`; non-additive post-MoE
   regions such as post-norms or mHC automatically delegate to `batch_split_inhomogeneous.py`):
   - **DeepSeek-V3 / DeepSeek-V3.2** (`deepseek3-671b`, `deepseek3.2-671b` with MLA, optional mHC,
     optional DSA `use_indexer=True` when `indexer_loss_scaling_factor == 0.0`, and optional
     Multi-Token Prediction `mtp_num_layers >= 1`)
   - **Kimi-K2** (`kimi-k2-1t`)
   - **Qwen3 MoE** (`qwen3-235b-a22b`, `qwen3-30b-a3b`, `qwen3-custom`, with or without shared
     experts)
   - **Mixtral** (`mixtral-8x7b`, `mixtral-8x22b`)
   - **Llama 4 Scout**, **Ming**, **Envy**, **GLM-5.1**, and future `RoutedMoE`-based decoder layers
2. **Inhomogeneous and mixed dense+MoE composite blocks (`batch_split_inhomogeneous.py`):**
   - **Gemma 4 MoE** (`gemma4-26b`, `[5 Sliding + 1 Global]` attention sub-layers per block)
   - **DeepSeek-V4** (`deepseek4-284b`, `deepseek4-1600b`, alternating `[HCA, CSA]` with 4D
     manifold-constrained hyper-connections `mhc_expansion_rate > 1`)
   - **DeepSeek-V4.1** (multi-segment blocks with growing dict hyper-connection carries)
   - **Llama 4 Maverick** (alternating dense and MoE sub-layers, grouped automatically so each dense
     sub-layer rides in region `A` of the following MoE sub-layer)
   - **GPT-OSS** (`gpt-oss-20b`, `gpt-oss-120b`, alternating `[Sliding, Global]` attention with sink
     logits)
   - **Qwen3.5 / Qwen3.8** (`Qwen3NextScannableBlock`, `[N-1 GatedDeltaNet + 1 FullAttention]`)

When a layer stack cannot be proven equivalent to the regular scan, it falls back cleanly to the
regular scan (or `prefetch_fsdp_weights` path), and a warning names the exact reason once per stack.
Common fallback reasons include:

- dense layers with no `RoutedMoE` call (for example the dense prefix of DeepSeek-V3 or dense-only
  models);
- composite blocks with inter-sublayer glue outside `layers_<i>` (such as Kimi-K3 Attention
  Residuals);
- unhandled `nnx.Intermediate` sows written during the layer call (such as active
  `indexer_loss_scaling_factor > 0` during dense indexer warmup), or delayed-scaling FP8
  amax-history state (use Qwix quantization instead);
- a decoder-layer argument that is batch-sized but not known to be batch-major, or a floating-point
  side input;
- pipeline-parallel stages;
- inference / KV-cache decoding (`model_mode != 'train'`), router replay
  (`forced_routed_experts`), or `parameter_memory_host_offload=True`;
- `moe_dropless_fallback='layer'`, `log_required_ragged_buffer_factor=True`, or
  `moe_log_max_load_ratio=True` (`moe_dropless_fallback='step'` is supported);
- `dropout_rate > 0`, `sparse_matmul=False`, `moe_use_fused_gmm3d=True`,
  `num_moe_emb_chunks > 0`, or `record_internal_nn_metrics=True`;
- in ragged all-to-all mode (`use_ring_of_experts=False`): `decoder_block=llama4`,
  `moe_tc_ragged_3d_dispatch=True`, EP axes absent from token batch/sequence sharding, or
  inhomogeneous MoE groups with differing `(num_experts, num_experts_per_tok, emb, ragged_buffer_factor)`;
- an odd per-device activation batch, or one smaller than 2.

`scan_layers=False` and `remat_policy=none` are rejected at config validation.

Padding tokens excluded from routing (`moe_exclude_padding_from_routing=True`, or elastic
`logical_global_batch_size_to_train_on`) stay excluded under batch split. The load-balance loss
weights each microbatch by its number of valid sequences, so the result matches the unsplit loss.
Token dropping (`capacity_factor > 0`) computes capacity per microbatch, so it can drop different
tokens than the unsplit run.

## When to enable `enable_batch_split`

- **Enable (`enable_batch_split=True`)** on **wide Expert-Parallel MoE workloads** (typically
  `ici_expert_parallelism >= 4`, with largest gains at `EP=16..32` on TPU7x) with standard
  self-attention or MLA (such as DeepSeek-V3 / Kimi-K2, Gemma 4 MoE, or DeepSeek-V4) where
  SparseCore EP token collectives are exposed and FSDP uses orthogonal ICI axes (for example `EP`
  over `(X, Y, core)` or `(Z, core)` on `SC0` and `FSDP` on the remaining torus axes on `SC1`).
- **Evaluate carefully / keep disabled (`enable_batch_split=False`, default)** when:
  - EP is narrow and FSDP dominates ICI bandwidth (for example `EP=4` with `FSDP=32` or FP8 256-chip
    `EP=16, FSDP=32`, where batch splitting can be neutral to slightly slower, up to `+1.2%`, due to
    smaller per-microbatch GMM tiles);
  - running **hybrid linear-attention recipes** such as Qwen3.5 / Qwen3.8
    (`[3 GatedDeltaNet + 1 FullAttention]`) when FSDP weight traffic already saturates shared chip
    ICI links or sequential chunk recurrences dominate TensorCore time: splitting into half-sized
    microbatches runs sequential Gated DeltaNet `conv1d` / `triangular_solve` recurrences twice per
    sub-layer without free ICI slack.

## Quick-start command (DeepSeek-V3 on TPU7x)

The command below runs a 15-layer DeepSeek-V3 with one MTP layer on 64 TPU7x chips (128 devices).
Only `enable_batch_split=True` turns on batch split. The other flags are the expert-parallel MoE
runtime that the benchmarks below use.

```bash
export LIBTPU_INIT_ARGS="\
  --xla_jf_spmd_threshold_for_windowed_einsum_mib=1000000 \
  --xla_tpu_enable_sparse_core_collective_offload_all_gather=true \
  --xla_tpu_enable_sparse_core_collective_offload_2d_all_gather=true \
  --xla_tpu_enable_sparse_core_collective_offload_3d_all_gather=true \
  --xla_tpu_use_single_sparse_core_for_all_gather_offload=true \
  --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true \
  --xla_tpu_use_single_sparse_core_for_reduce_scatter_offload=true \
  --xla_tpu_enable_concurrent_sparse_core_offloading=true \
  --xla_tpu_enable_offloading_copy_to_sparsecore=false \
  --xla_tpu_num_sparse_cores_for_gather_offloading=1 \
  --xla_tpu_num_sparse_cores_for_scatter_offloading=1 \
  --xla_tpu_scoped_vmem_limit_kib=65472"

python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  model_name=deepseek3-671b \
  override_model_config=True \
  base_num_decoder_layers=15 \
  mtp_num_layers=1 \
  per_device_batch_size=2 \
  max_target_length=4096 \
  ici_fsdp_parallelism=4 \
  ici_expert_parallelism=32 \
  scan_layers=True \
  shard_mode=explicit \
  attention=flash \
  enable_batch_split=True \
  prefetch_fsdp_weights=True \
  prefetch_fsdp_defer_grad_reduce_scatter=True \
  moe_flat_fsdp_weights=True \
  sparse_matmul=True \
  use_ring_of_experts=True \
  moe_topk_before_ep_all_gather=True \
  use_ragged_sort=True \
  moe_tc_ragged_sort=True \
  moe_tc_ragged_flatten_block_size=256 \
  moe_tc_ragged_weights_on_activation=True \
  moe_tc_window_routing=True \
  ragged_buffer_factor=2 \
  use_tokamax_gmm=True \
  use_gmm_v2=True \
  moe_tc_ragged_3d_gmm=True \
  prefuse_moe_weights=False \
  moe_gmm_v2_dlhs_transpose_rhs=True \
  moe_accumulate_wi_dlhs=True \
  moe_3d_dlhs_partial_sum=True
```

For multi-slice runs (for example `dcn_data_parallelism=2` or `dcn_fsdp_parallelism=2`), also
offload cross-slice all-reduces to SparseCore with
`--xla_tpu_enable_sparse_core_collective_offload_all_reduce=true`. Otherwise the flag set above
fails to compile under `dcn_data_parallelism > 1`. The flag sets in
`benchmarks/deepseek3_671b_tpu7x/xla_flags.py` (`BASE_FLAGS` plus `SINGLE_SPARSE_CORE_ALL_REDUCE`)
include it. Cross-slice FSDP and EP collectives are automatically left unpinned.

`use_gmm_v2=True` requires `moe_tc_ragged_3d_gmm=True` and `prefuse_moe_weights=False`. The log
line `enable_batch_split=True: batch-splitting <layer> (<n> layers)` confirms that a stack is
batch-split.

## Benchmark results (64 TPU7x chips, `4x4x4`)

Matched A/B step-time comparisons (`enable_batch_split=False` vs. `enable_batch_split=True`,
`max_target_length=4096`, `prefetch_fsdp_weights=True`, `prefetch_fsdp_defer_grad_reduce_scatter=True`)
on 64 TPU7x chips (`128` TensorCores). `chunk2` is the flag-off run with `num_moe_token_chunks=2`.
Like every row, `pdbs=1` rows engage batch-split only when the effective activation batch shard per
device is even and at least 2 (see above); on standard single-slice `EP * FSDP = num_devices`
meshes, set `per_device_batch_size >= 2` (even) so batch-split engages instead of falling back with
a warning:

| Model & configuration                                                                    | `enable_batch_split=False` | `enable_batch_split=True` | Step-time delta        |
| ---------------------------------------------------------------------------------------- | -------------------------- | ------------------------- | ---------------------- |
| **DeepSeek-V3 671B** (15L + 1 MTP, BF16, `pdbs=1`, `EP=32` on `SC0`, `FSDP=4` on `SC1`)  | 1115.3 ms                  | **975.0 ms**              | **−140.3 ms (−12.6%)** |
| **Gemma 4 26B MoE** (30L `[5 Sliding + 1 Global]`, FP8, `pdbs=2`, `DP=16, FSDP=2, EP=4`) | 2155.9 ms                  | **1935.2 ms**             | **−220.8 ms (−10.2%)** |
| **DeepSeek-V3 671B** (15L + 1 MTP, FP8, `pdbs=1`, `EP=32` on `SC0`, `FSDP=4` on `SC1`)   | 965.5 ms (947.0 ms chunk2) | **887.5 ms**              | **−78.0 ms (−8.1%)**   |
| **DeepSeek-V4 284B** (12L `[1 HCA + 1 CSA]` + 4D mHC, FP8, `pdbs=2`, `FSDP=16, EP=8`)    | 3483.4 ms                  | **3402.9 ms**             | **−80.4 ms (−2.3%)**   |
| **Kimi-K2 1T** (9L, `E=384`, FP8, `pdbs=2`, `FSDP=16, EP=8`, `moe_flat_fsdp_weights`)    | 1043.1 ms                  | **1039.3 ms**             | **−3.7 ms (−0.4%)**    |
| **Mixtral-8x22B** (16L, `shared_experts=0`, FP8, `pdbs=2`, `FSDP=32, EP=4`)              | 1772.1 ms                  | **1770.2 ms**             | **−1.9 ms (−0.1%)**    |

### Full 61-layer + 1-MTP DeepSeek-V3 671B scaling (`128` to `1,024` TPU7x chips)

Matched A/B steady-state step times (`max_target_length=4096`, `61` decoder layers + `1` MTP layer,
`moe_flat_fsdp_weights=True`, `moe_accumulate_wi_dlhs=True`, `moe_3d_dlhs_partial_sum=True`; the
table below used `per_device_batch_size=1` where the per-device activation shard was even, and
tuned `remat_policy=custom` — for standard `per_device_batch_size=2` runs on 128 chips, use
`remat_policy=full` to stay within 96 GiB HBM, and on 512 chips use `EP=16, FSDP=64` if your
physical mesh cannot place `EP=32` without splitting physical axes):

| Slice chips (`topology`)                                     | Precision | `enable_batch_split=False` | `enable_batch_split=True` | Step-time delta         |
| ------------------------------------------------------------ | --------- | -------------------------- | ------------------------- | ----------------------- |
| **128** (`1 × 4x4x8`, `EP=16` on `SC0`, `FSDP=16` on `SC1`)  | BF16      | 4463.2 ms                  | **4089.7 ms**             | **−373.5 ms (−8.4%)**   |
| **128** (`1 × 4x4x8`, `EP=16` on `SC0`, `FSDP=16` on `SC1`)  | FP8       | 3799.5 ms (3726.2 chunk2)  | **3706.8 ms**             | **−92.6 ms (−2.4%)**    |
| **256** (`1 × 4x8x8`, `EP=16` on `SC0`, `FSDP=32` on `SC1`)  | BF16      | 4598.2 ms                  | **4326.7 ms**             | **−271.6 ms (−5.9%)**   |
| **256** (`1 × 4x8x8`, `EP=16` on `SC0`, `FSDP=32` on `SC1`)  | FP8       | 3878.9 ms (3776.6 chunk2)  | 3926.6 ms                 | +47.7 ms (+1.2%)        |
| **512** (`1 × 4x4x32`, `EP=32` on `SC0`, `FSDP=32` on `SC1`) | BF16      | 5000.5 ms                  | **4617.8 ms**             | **−382.8 ms (−7.7%)**   |
| **512** (`1 × 4x4x32`, `EP=32` on `SC0`, `FSDP=32` on `SC1`) | FP8       | 4337.5 ms (4151.5 chunk2)  | **4147.1 ms**             | **−190.4 ms (−4.4%)**   |
| **1024** (`2 × 4x4x32`, `DCN_DP=2`, `EP=32, FSDP=32`)        | BF16      | 9340.4 ms                  | **7142.0 ms**             | **−2198.5 ms (−23.5%)** |

## XProf trace comparison (batch-split OFF vs. ON)

The annotated XProf Trace Viewer captures below compare steady-state forward MoE layers on identical
millisecond window widths, stacking `/device:TPU:0` (TensorCore), `SparseCore 0` (EP dispatch and
combine collectives), and `SparseCore 1` (FSDP weight prefetch). Vertical purple markers show exact
layer boundaries and horizontal brackets measure per-layer duration.

### DeepSeek-V3 61L + 1 MTP BF16 (256 TPU7x chips, EP=64 · FSDP=8, seq=2048, −13.6% step time)

![DeepSeek-V3 61L+1MTP BF16 256-chip EP=64 batch-split OFF annotated XProf trace showing 24.1 ms exposed EP stalls per layer](../../_static/batch_split_dsv3_bf16_ep64_off.png)

*Batch-split OFF (47.4 ms Layer k, avg 52.6 ms/layer): SparseCore 0 sits idle during the 3.9 ms
full-batch MLA attention kernel, then TensorCore stalls 10.2 ms on EP dispatch and 13.9 ms on EP
combine (24.1 ms exposed per layer, >50% of layer time) around full-batch `m=65k` MoE GMMs (42.3%
exposed TensorCore comms).*

![DeepSeek-V3 61L+1MTP BF16 256-chip EP=64 batch-split ON annotated XProf trace showing two complete layers fitting in 96 ms](../../_static/batch_split_dsv3_bf16_ep64_on.png)

*Batch-split ON (36.6 ms + 46.9 ms, avg 41.8 ms/layer, −20.6% forward decoder): Two complete forward
layers plus the start of Layer k+2 finish inside the exact same 96 ms window. Halving attention
(2.0 + 2.1 ms) and GMMs (`m=32k`) keeps SC0 streaming continuously across layer boundaries, cutting
combine stalls from 13.9 ms to 1.9–2.1 ms (−86%), exposed comms from 42.3% to 27.0% (−1,572 ms),
and step time from 8,318 ms to 7,189 ms (−13.6%).*

### Qwen3-235B BF16 (128 TPU7x chips, −10.22% step time)

![Qwen3-235B BF16 batch-split OFF annotated XProf trace showing one 38.7 ms layer fitting in 55 ms](../../_static/batch_split_qwen235_bf16_off.png)

*Batch-split OFF (38.7 ms/layer): Only one complete forward layer fits in 55 ms as TensorCore and
SparseCore 0 alternate between compute and exposed 5.0–9.5 ms EP stalls.*

![Qwen3-235B BF16 batch-split ON annotated XProf trace showing two complete layers fitting in 55 ms](../../_static/batch_split_qwen235_bf16_on.png)

*Batch-split ON (23.1 ms + 28.0 ms, avg 25.6 ms/layer, −34%): Two complete forward layers finish in
the same 55 ms window with continuous SC0 streaming, cross-boundary `mb1` combine overlap, and
3-way concurrency across TensorCore GMMs, SC0 EP combine, and SC1 FSDP prefetch.*

### DeepSeek-V4 284B 40L BF16 Inhomogeneous MoE (128 TPU7x chips, EP=64 · FSDP=4, −17.0% step time)

![DeepSeek-V4 284B BF16 128-chip EP=64 batch-split OFF annotated XProf trace showing 129.3 ms inhomogeneous block with 53.5 ms exposed EP stalls](../../_static/batch_split_dsv4_bf16_ep64_off.png)

*Batch-split OFF (129.3 ms per 2-sub-layer block: 59.6 ms Group 0 + 67.6 ms Group 1): SparseCore 0
sits idle for 13.6 ms and 21.6 ms during full-batch mHC attention and the indexer, followed by
10.7 ms EP dispatch and 15.9–16.2 ms EP combine stalls per sub-layer (32.6% exposed TensorCore
comms, 14.0% MXU).*

![DeepSeek-V4 284B BF16 128-chip EP=64 batch-split ON annotated XProf trace showing 111.7 ms inhomogeneous block with continuous SC0 streaming](../../_static/batch_split_dsv4_bf16_ep64_on.png)

*Batch-split ON (111.7 ms per 2-sub-layer block: 49.2 ms Group 0 + 61.5 ms Group 1, finishing 18 ms
sooner inside the same 133 ms window): Automatic inhomogeneous partitioning
(`batch_split_inhom_fwd_g0/g1`, zero model adapters) halves attention and MoE GMMs (`m=49k`) and
streams SC0 collectives across both sub-layer boundaries, cutting Group 0 combine stalls from
15.9 ms to 2.9 ms (−82%), exposed comms from 32.6% to 21.8% (−1,099 ms), and step time from
7,563 ms to 6,275 ms (−17.0%, MXU 14.0% → 17.3%).*

## Ragged all-to-all mode (`use_ring_of_experts=False`)

Setting `use_ring_of_experts=False` alongside `enable_batch_split=True` and `sparse_matmul=True`
runs batch-split over `ragged_all_to_all` (`src/maxtext/layers/batch_split_ragged.py`) on both GPU
and TPU. Each microbatch computes local top-k routing before dispatch, sends tokens and routing
weights across EP ranks via `ragged_all_to_all`, weights expert outputs on the expert side so
`combine` stays linear and weight-free, and carries microbatch-1 routing metadata across the scan
boundary (`F4(L) -> F1(L+1)`).

On TPU meshes, `batch_split_ragged.py` carries routing weights in a separate 1D `float32`
`ragged_all_to_all` (except row-wise FP8 `dispatch_bwd`, which keeps the co-packed wire) so token
rows preserve width `D` and use rank-3 `[rows, D // 128, 128]` tiling when `D % 1024 == 0`, passes
precomputed reverse routing to custom-VJP backward legs so no extra offset `all_to_all`
collectives are emitted, and splits receive-buffer handling by leg: uninitialized `jax.lax.empty`
without masking on unquantized `dispatch` when tail rows need not be zero and on deferred
quantization; `jax.lax.empty` plus post-collective `"prefix"`/`"segments"` zero masks on
eager-quantized `dispatch`, `fixed` `dispatch_bwd`, row-wise `combine` forward, eager-quantized
`combine_bwd`, 1D weight collectives, and rank-3 unquantized `dispatch_bwd` and `combine` forward;
and zero-initialized buffers on unquantized `dispatch` requiring zero tail rows, `fixed`-scale
`combine` forward (eager and pre-quantized), unquantized `combine_bwd` and `combine` VJP backward,
row-wise FP8 `dispatch_bwd`, and untiled (`D % 1024 != 0`) unquantized token legs. Off TPU (GPU),
per-row weight co-packing and existing receive-buffer initialization remain unchanged.

Because two microbatch receive buffers are live concurrently, set `ragged_buffer_factor > 0`
(for example `1.25` to `2.0`) at wide EP (`ici_expert_parallelism > 1`) rather than the dropless
default `ragged_buffer_factor=-1`, and monitor `moe_has_overflow`. On TPU7x 3D torus meshes,
Ring-of-Experts (`use_ring_of_experts=True`) remains the faster collective; ragged all-to-all
provides a hardware-neutral path targeting wide-EP GPU (NVLink/NVSwitch) domains while still
reducing step time versus unsplit ragged all-to-all on TPU7x.

### TPU7x DeepSeek-V3 15L + 1 MTP (128 chips, EP=16 · FSDP=16): `r2a_bs_off` vs. `r2a_bs_on` vs. `roe_bs_on`

![DeepSeek-V3 15L TPU7x r2a_bs_off forward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_r2a_bs_off_fwd.png)

![DeepSeek-V3 15L TPU7x r2a_bs_off backward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_r2a_bs_off_bwd.png)

![DeepSeek-V3 15L TPU7x r2a_bs_on forward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_r2a_bs_on_fwd.png)

![DeepSeek-V3 15L TPU7x r2a_bs_on backward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_r2a_bs_on_bwd.png)

![DeepSeek-V3 15L TPU7x roe_bs_on forward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_roe_bs_on_fwd.png)

![DeepSeek-V3 15L TPU7x roe_bs_on backward XProf trace](../../_static/batch_split_r2a_tpu7x_dsv3_roe_bs_on_bwd.png)

### GB300 GPU DeepSeek-V3 (`fp8_full`, `ragged_dot`, `use_ring_of_experts=False`): `r2a_bs_off` vs. `r2a_bs_on`

![DeepSeek-V3 16L 8x GB300 EP=8 r2a_bs_off backward XProf trace](../../_static/batch_split_r2a_gb300_8gpu_r2a_bs_off_bwd.png)

![DeepSeek-V3 16L 8x GB300 EP=8 r2a_bs_on forward F1-F4 XProf trace](../../_static/batch_split_r2a_gb300_8gpu_r2a_bs_on_fwd.png)

![DeepSeek-V3 16L 8x GB300 EP=8 r2a_bs_on backward B4-B1 XProf trace](../../_static/batch_split_r2a_gb300_8gpu_r2a_bs_on_bwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 r2a_bs_off backward XProf trace](../../_static/batch_split_r2a_gb300_64gpu_r2a_bs_off_bwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 r2a_bs_on forward F1-F4 XProf trace](../../_static/batch_split_r2a_gb300_64gpu_r2a_bs_on_fwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 r2a_bs_on backward B4-B1 XProf trace](../../_static/batch_split_r2a_gb300_64gpu_r2a_bs_on_bwd.png)

## TransformerEngine NCCL-EP MoE mode (`te_moe_block=True`)

On NVIDIA GPUs with TransformerEngine (builds providing JAX EP/MoE symbols, e.g. TE 2.21+ / 3.1+), setting `te_moe_block=True` alongside
`enable_batch_split=True` runs batch-split directly over TE NCCL-EP dispatch/combine,
MXFP8/current-scaling grouped GEMM, and cuDNN CuTeDSL GLU/dGLU kernels
(`src/maxtext/layers/batch_split_te_moe.py`).

Two additional GPU-only options further reduce communication overhead and peak HBM under
`shard_mode=auto` with `quantization=te_fp8_currentscaling`:

- `te_fp8_prefetch_dense=True`: quantizes each Attention and Shared-Expert kernel shard once per
  layer with `AmaxScope.FSDP`, prefetches the FP8 kernel 1 layer ahead in forward (2 layers ahead in
  backward with `batch_split_recompute_moe_input=True`), shares it across both microbatches, and
  sums `MB0 + MB1` local weight-gradient partials before a single `psum_scatter` per leaf (`2x`
  reduction in dense AG and RS bytes).
- `batch_split_recompute_moe_input=True`: drops stacked per-layer MoE input and MLA latent residuals
  by linearizing layer `k-1` attention at the start of backward layer `k` while preserving `context`
  (`O + lse`), reducing peak HBM by ~30 GiB on 64x GB300 so `pdbs=10` fits in pure HBM.

### GB300 GPU DeepSeek-V3 671B (`te_moe_block=True`, 64x GB300, `EP=64`, `pdbs=8`, `seq=4096`): `BS=off` vs. `BS=on`

![DeepSeek-V3 671B 64x GB300 EP=64 TE MoE BS=off forward XProf trace](../../_static/batch_split_te_moe_gb300_64gpu_pdbs8_bs_off_fwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 TE MoE BS=on forward XProf trace](../../_static/batch_split_te_moe_gb300_64gpu_pdbs8_bs_on_fwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 TE MoE BS=off backward XProf trace](../../_static/batch_split_te_moe_gb300_64gpu_pdbs8_bs_off_bwd.png)

![DeepSeek-V3 671B 64x GB300 EP=64 TE MoE BS=on backward XProf trace](../../_static/batch_split_te_moe_gb300_64gpu_pdbs8_bs_on_bwd.png)
