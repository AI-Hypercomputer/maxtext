<!--
 Copyright 2024 Google LLC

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

# Optimization

Explore techniques for maximizing performance, including model customization, sharding strategies, Pallas kernels, benchmarking, and pipeline profiling.

````{grid} 1 2 2 2
---
gutter: 2
---
```{grid-item-card} 🛠️ Customizing Model Configs
:link: optimization/custom_model
:link-type: doc

Optimize and customize your LLM model configurations for higher performance (MFU) on TPUs.
```

```{grid-item-card} 🥞 Sharding Strategies
:link: optimization/sharding
:link-type: doc

Choose efficient sharding strategies (FSDP, TP, EP, PP) using Roofline Analysis and understand arithmetic intensity.
```

```{grid-item-card} ⚡ Pallas Kernels
:link: optimization/pallas_kernels_performance
:link-type: doc

Optimize with Pallas kernels for fine-grained control.
```

```{grid-item-card} 📈 Benchmarking & Tuning
:link: optimization/benchmark_and_performance
:link-type: doc

Guide to setting up benchmarks, performing performance tuning, and analyzing metrics.
```

```{grid-item-card} 🔁 FSDP Weight Prefetching
:link: optimization/fsdp_prefetch
:link-type: doc

Overlap the FSDP all-gather of the next layer's weights with the current layer's compute.
```

```{grid-item-card} ♊ Generalized Batch-Split Scheduling
:link: optimization/batch_split
:link-type: doc

Interleave two microbatches across an 8-phase pipeline to hide Expert-Parallel MoE token collectives under compute.
```

```{grid-item-card} ⏩ Dual-pipe Gradient Accumulation
:link: optimization/dualpipe_training
:link-type: doc

Experimental layer-level 1F1B schedule that overlaps one microbatch's backward with the next microbatch's forward.
```

```{grid-item-card} 🔀 Shard Mode: explicit vs auto
:link: optimization/shard_mode_performance
:link-type: doc

Measured HLO and xprof comparison of `shard_mode: explicit` against `shard_mode: auto` on the onboarded models.
```

```{grid-item-card} ⏱️ Pipeline Parallelism Profiling
:link: optimization/pipeline_parallelism_profiling
:link-type: doc

Automatic multi-stage XProf trace augmentation, cross-host clock alignment, and schedule extensibility.
```
````

```{toctree}
---
hidden:
maxdepth: 1
---
optimization/custom_model.md
optimization/sharding.md
optimization/fsdp_prefetch.md
optimization/batch_split.md
optimization/custom_mesh_and_rule.md
optimization/pallas_kernels_performance.md
optimization/benchmark_and_performance.md
optimization/shard_mode_performance.md
optimization/pipeline_parallelism_profiling.md
optimization/dualpipe_training.md
```
