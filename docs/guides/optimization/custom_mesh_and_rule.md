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

# Customizing mesh and rule for advanced sharding features in MaxText

## How `custom_mesh_and_rule` Works

In MaxText, the `custom_mesh_and_rule` configuration allows you to completely override the default device mesh and logical axis rules used for sharding. Instead of relying on the standard rules defined in the main configuration (`base.yml`), you can point this parameter to a specific YAML file located in the `src/maxtext/configs/custom_mesh_and_rule/` directory.

When you specify a rule name (e.g., `custom_mesh_and_rule=pure-fsdp`), MaxText loads the corresponding YAML file and applies its specific:

- `mesh_axes`: The physical layout of the devices.
- `data_sharding`: Axes used for sharding input data.
- `context_sharding`: Which physical axis plays the role of context parallelism.
- `logical_axis_rules`: The precise mapping of logical tensor axes to physical device mesh axes.

## When to Use Custom Meshes and Rules

While MaxText's default sharding strategies handle most standard models and configurations effectively, you may need to define custom meshes and rules in the following scenarios:

- **Simplifying logical rules:** If you are training on a smaller cluster where only one or two axes are necessary, a simplified, custom logical rule focusing exclusively on those axes can significantly streamline the sharding debugging process.
- **Managing large-scale training:** At scale, you must carefully dictate how specific tensors are sharded or replicated to respect HBM and sharding dimension limits. For example, if a `q_lora` tensor with a dimension of 512 is sharded across FSDP, Expert, and Context axes, an error will occur if the product of these axes exceeds 512. A custom rule allows you to drop conflicting axes to prevent these dimension overflows.
- **Implementing advanced sharding features:** To maximize performance, you might want to repurpose specific axes dynamically based on the layer. For instance, you could configure the Expert axis to handle Context parallelism outside of Mixture of Experts (MoE) layers. Achieving this level of granular flexibility requires custom sharding rules.

## Pre-Defined Sharding Configurations

MaxText currently provides several ready-to-use custom mesh and rule configurations:

### `pure-fsdp.yml`

This rule relies entirely on Fully Sharded Data Parallelism (FSDP). It maps all activations and weights directly to the `fsdp` mesh axis. This is the recommended sharding strategy for small-scale training, as it simplifies the overall configuration and makes debugging significantly easier.

### `ep-as-cp.yml`

This rule utilizes the `data`, `stage`, `fsdp`, and `expert` axes. Its defining feature is that it repurposes the `expert` axis to handle context parallelism in all components *except* for the core dense Mixture of Experts (MoE) layers (i.e., the computations between Expert Parallelism all-to-all communications). By reusing the expert dimension to shard the sequence length in non-MoE layers, it enables fractional batch size to reduce HBM usage.

### `cp-as-ep.yml`

Similar in philosophy to `ep-as-cp.yml`, this configuration explicitly includes the `context` axis in the mesh layout alongside `data`, `stage`, `fsdp`, and `expert`. While context sharding is mapped to the `context` axis globally, within MoE components, this `context` axis dynamically shifts to perform expert parallelism instead of FSDP. This custom rule supports using CP and EP together. It shards `activation_embed_and_logits_batch_sequence` over `['data', 'stage', 'fsdp', 'expert', 'context']` (with `context` minor) so vocabulary tiling (`num_vocab_tiling > 1`) keeps the flattened `[batch, length]` logits sharded across `context`, and defines `mlp_moe_out: ['fsdp']` / `embed_moe_out: []` so opting into `moe_wo_fsdp_on_mlp=True` shards `RoutedMoE.wo` (`[experts, mlp, embed]`) over FSDP on its intermediate `mlp` dimension instead of its `embed` dimension (avoiding a major-dimension transpose before the backward weight-gradient reduce-scatter; Orbax reshards global `[experts, mlp, embed]` arrays automatically on checkpoint restore, and `moe_mlp_dim` must be divisible by the FSDP size).

### `tp-as-ep.yml`

Similar in philosophy to `cp-as-ep.yml`, but for the `tensor` axis. Attention and dense layers keep using `tensor` for tensor parallelism, while inside the routed MoE the `tensor` axis joins `expert` as expert parallelism (`exp` maps to `['expert', 'tensor']`). Routed expert weights are no longer sharded on their hidden (`mlp`) dimension, and tokens entering the MoE are split over `tensor` on the sequence dimension (through the `activation_norm_length_routed` / `activation_embed_routed` rules, which every other rule set keeps equal to the residual rules) so each expert x tensor shard dispatches distinct tokens. This removes tensor-axis collectives from expert-expanded activations, which helps fine-grained MoE models whose per-expert hidden dimension is small. It requires `sparse_matmul=True`, `mlp_bias=False`, tensor parallelism > 1, and `num_experts` divisible by expert x tensor parallelism.

### `cp-as-ep-dense-no-cp.yml` and `cp-as-ep-dense-fsdp.yml`

Variants of `cp-as-ep.yml` that take the dense weights (`embed`, `embed_attn`, `q_lora`, `kv_lora`, `o_lora_up_proj`: attention, MLA latent up-projections, shared-expert projections, the shared-expert gate, and routers that use `embed` such as Qwen3/Qwen3.5; DeepSeek-style routers use `embed_router`, which is already on `['fsdp']`) off the `context` axis. Under `cp-as-ep` they are sharded over `fsdp` x `context` x `expert`, so every all-gather of them spans all devices and also synchronizes the context ranks, which do unequal attention work under causal context parallelism. `cp-as-ep-dense-no-cp.yml` shards them over `fsdp` x `expert` and `cp-as-ep-dense-fsdp.yml` over `fsdp` only, so those all-gathers run in independent groups of `fsdp` x `expert` (or `fsdp`) devices, at the cost of replicating the weights and their gradients `context`-way (`context` x `expert`-way).

Both rules also map `embed_grad` to the token axes (`['fsdp', 'expert', 'context']` in `cp-as-ep-dense-no-cp.yml` so `context` is minor and the post-reduce-scatter `context` all-gather needs no `collective-permute`, and `['fsdp', 'context', 'expert']` in `cp-as-ep-dense-fsdp.yml`). With `embed_grad` mapped (`dense_grad_reduce=reduce_scatter`, the default), `linears.route_dense_weight_grad` reduce-scatters each divisible dense weight gradient over all token axes and, across an optimization barrier, all-gathers the shard over the replicated axes; setting `dense_grad_reduce=all_reduce` drops `embed_grad` so GSPMD leaves an unbarred reduction over the weight's sharded axes plus an all-reduce of the shard over the replicated axes (which XLA:TPU folds into a combined full-weight all-reduce across all token axes, trading higher collective bytes for zero optimization barriers and cross-weight collective fusion). The GatedDeltaNet projections (`embed_gdn`), activations, the vocabulary weights and the routed experts are sharded exactly as in `cp-as-ep.yml`, and `RoutedMoE` keeps `("context", "expert")` as its expert-parallel axes.

### `ep-as-dp.yml`

Different with the rule in `base.yml`, this rule configures expert physical axis to function as data parallelism rather than FSDP. This removes the constraint where FSDPxEP is limited by specific model dimensions, particularly for small tensors such as attention projections. Ultimately, this change benefits large-scale training.

### `fsdp-as-dp-for-attn.yml`

Built on `ep-as-dp.yml` for large-scale training where the FSDP rank is large enough that small-weight all-gathers become latency bound. Attention weights (`q_lora`, `kv_lora`, `o_lora_up_proj`, `embed_attn`) are sharded on the smaller `expert` axis and replicated over `fsdp` / `fsdp_transpose`, the tiny MoE router weight (`embed_router`) is fully replicated (`[]`), and the larger routed and shared expert weights remain sharded on `fsdp` / `fsdp_transpose`.

### `fsdp-as-dp-for-attn-rf.yml`

Identical to `fsdp-as-dp-for-attn.yml` except that the MoE router weight (`embed_router`) is sharded on `fsdp` (as in `ep-as-dp.yml`) instead of being fully replicated. With a replicated router, GSPMD reduces the `bf16[embed, num_experts]` router gradient with a synchronous TensorCore all-reduce over every device inside the backward scan loop; sharding it on `fsdp` does not remove the reduction (the gradient is still a partial sum over every batch axis, including `expert`), but splits it into a reduce-scatter over `fsdp` plus an all-reduce of only the `[embed / fsdp, num_experts]` shard over the remaining batch axes (`data`, `fsdp_transpose`, `expert`), at the cost of a small forward/remat all-gather. Prefer this variant at large FSDP ranks when the router-gradient all-reduce shows up as exposed time in the backward pass.

### `shard-exp-on-fsdp`

When enabled, this shards the expert dimension of the MoE weights across the FSDP axis. It requires `num_experts` to be a multiple of FSDP rank and is particularly useful when using the Muon optimizer.

### `pipeline-large-moe.yml`

Designed specifically to optimize pipeline parallelism for extremely large-scale MoE jobs (such as DeepSeek models). It defines the physical axes: `data`, `stage`, `fsdp`, `tensor`, `context`, and `expert`. To prevent dimension limit errors, it intentionally disables expert weight sharding on the (typically small) `q_lora` dimension. Furthermore, tensor and expert parallelism are strictly preserved to support advanced pipelining features like `pipeline_fsdp_ag_one` and `pipeline_fsdp_ag_per_repeat`.

## Protecting Configurations with Sharding Dump

Because custom sharding rules are highly specific and sensitive to changes in model architecture, MaxText uses an automated **Sharding Dump** mechanism to protect them against regressions.

1. **Dumping State:** The `tests/utils/sharding_dump.py` tool generates an abstract state representation of how tensors are sharded across the mesh for a given model, topology, and `custom_mesh_and_rule`. It outputs this layout into a JSON file.
2. **Comparison Testing:** In `tests/unit/sharding_compare_test.py`, test cases instantiate models with specific custom mesh rules and compare the generated sharding JSON against known-good "golden" files stored in `tests/utils/sharding_info/`.
3. **Regression Prevention:** If a code change inadvertently alters the sharding layout (for example, causing an activation to un-shard and run out of memory), the comparison test will fail, alerting developers before the issue affects actual large-scale training jobs.
