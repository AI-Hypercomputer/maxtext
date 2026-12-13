<!--
 # Copyright 2023–2026 Google LLC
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
 -->

# m3 — Modern MaxText Models

m3 organizes models as a model garden: one self-contained directory per model family. A family
defines its own attention, MLP and decoder blocks instead of routing through a shared attention
class and a central `Decoder`, so a model can be read top to bottom in one place. Scalability
concerns are applied as post-construction transforms rather than branched on inside model code.

> **Status: scaffolding.** Opt in with `use_m3_model=true`. `qwen3-0.6b` has been tested
> for correctness here, but performance features are not yet available.
> Legacy `src/maxtext/layers/` remains the production path
> until the migration milestones complete.

For the motivation, design rationale, and alternatives considered, see the
[m3 design doc](DESIGN.md).

## Layout

```text
m3/
  core/      # RoPE, sharding, interfaces, checkpoint, data — only what NNX lacks
  infra/     # remat, pipeline, scan, quantization, offload — applied after construction
  configs/   # TrainingConfig, the command-line parser, the pyconfig bridge, diffusion configs
  models/    # one directory per model family (model + <family>_config.py) + create_model dispatch
  train/     # m3's own training loop (one of two supported drivers)
  diffuser_pipelines/  # diffusion model inference pipelines: checkpoint loading, denoising loop, VAE decode; driven by inference/sample.py
```

There is no `layers/` directory: NNX *is* the layer library.

## Architecture rules

1. **Use NNX built-ins directly.** Compose `nnx.Linear`, `nnx.Einsum`, `nnx.Embed`, `nnx.RMSNorm`,
   `nnx.Dropout` and `nnx.List` as-is — no wrapper layer classes, no Linen, no bridges.
2. **Models own their architecture.** Each model file defines its own attention, MLP and decoder
   block. No shared attention class parameterized for every variant, and no model-name branching.
   Some duplication across model files is cheaper than a 60-parameter shared layer.
3. **Sharding is an annotation.** Models receive a `Sharding` instance at construction and refer to
   logical axis names only (`"embed"`, `"heads"`, `"mlp"`). Model code never names physical mesh
   axes or devices. Models are constructed inside `jax.sharding.set_mesh(mesh)`, on one device as
   on many: Flax places parameters from their metadata at construction and raises without a mesh.
   Top-level models also store `self.mesh = mesh` for drivers such as legacy `train.py` whose
   `loss_fn` reads `model.mesh`.
4. **Infrastructure stays out of model code.** No `maybe_remat`, no `dot_general` injection, no
   `model_mode` conditionals. Only zero-cost annotations belong in `__call__`: sharding specs and
   `checkpoint_name` tags.
5. **Config-driven.** Typed, frozen Pydantic configs select the architecture (`ModelConfig`) and
   the training run (`TrainingConfig`); see [Configuration](#configuration).
6. **Readability is a feature.** A model file should read top to bottom without jumping through a
   shared decoder.

## Configuration

An m3 run is described by two frozen Pydantic configs that reject unknown fields (`extra="forbid"`):

* **`ModelConfig`** (`models/model_config.py`): the architecture, with HuggingFace field names
  (`hidden_size`, `num_hidden_layers`, ...). Each family subclasses it in
  `models/<family>/<family>_config.py` (for example `Qwen3Config`, `DeepseekV3Config`), with
  presets as classmethods and its own validators. `models/registry.py`'s `MODEL_GARDEN_REGISTRY`
  maps every m3 model name to its preset; `ModelConfig.from_model_name(name, **overrides)`
  returns it with validated overrides.
* **`TrainingConfig`** (`configs/training_config.py`): everything about the run, grouped into
  sub-configs (mesh, transforms, optimizer, ...). Field names follow `base.yml`.
  `validate_training_config` checks the pair together: supported mesh axes and dimensions that
  must divide the mesh.

Both come from one of:

* **Command-line flags**, `configs/cli_parser.parse_args(argv)`: `--model_name` picks the preset,
  `--model.<field>` overrides it, and other flags set `TrainingConfig` fields (see the module
  docstring for the flag syntax).
* **`base.yml key=value` runs**, through `configs/pyconfig_bridge.from_pyconfig(config)`, which
  translates a `pyconfig` object and fails fast on settings neither config can express.

m3-only models have no model YAML but still work with `base.yml`: `pyconfig` falls back to the
registered preset (`ModelConfig.to_pyconfig_dict()`). That fallback and the bridge are
transitional; they go away once pre-training reads `TrainingConfig` directly.

## Precision and quantization

Precision follows legacy MaxText's mixed-precision pattern — float32 master weights and optimizer
moments, bfloat16 compute, float32 loss — and each concern lives in exactly one place:

| Concern | Where | Config |
| :---- | :---- | :---- |
| Parameter storage dtype (master weights) | `param_dtype=` on every NNX layer at construction | `weight_dtype` |
| Compute dtype | `dtype=` on every NNX layer at construction | `dtype` |
| Float32 islands (softmax, logits, routing, MoE combine) | the model's own arithmetic | — |
| Matmul precision for float32 operands | `jax.default_matmul_precision` around setup and the step (`train/loop.py`) | `matmul_precision` |
| Quantized (int4 / int8 / fp4 / fp8 / MX) matmuls | `infra.quantization.maybe_quantize`, after construction | `quantization` |

`matmul_precision` matters only when matmul operands are float32: on TPU `default` runs them as
one bfloat16 pass, `highest` as full float32. With bfloat16 compute it changes nothing, as in
legacy, where it is threaded into every `DenseGeneral`.

Quantization is a transform (`train/loop.py::setup_model`), applied with qwix by interception:
nothing in a model file changes, parameters stay `nnx.Param` with their paths, and the transform
asserts that. What it quantizes is decided structurally: every `nnx.Linear`, `nnx.LinearGeneral`
and `nnx.Einsum` under the decoder stack (`decoder/layers…`), including MoE routers (anything under
a `gate` module) unless `quantize_router_proj=false`, as in legacy. Each of those layers performs one weight matmul, and the qwix rule lists their
exact paths, so attention scores, the MoE combine and anything else a block computes in its own
`__call__` are never matched — nor are the embedding, the LM head or norms, which sit outside the
stack. The converse is checked too: a module under the stack that holds a weight without being one
of those layers is refused by name rather than left in full precision silently. Today that is
Qwen3-VL, whose language-model attention still uses a hand-rolled `DenseGeneral` (rule 1).

| `quantization=` | weights, activations | gradients | backend |
| :---- | :---- | :---- | :---- |
| `int4` | int4 | int4 | qwix |
| `int8` | int8 | int8 | qwix |
| `fp4` | float4_e2m1fn | float4_e2m1fn | qwix |
| `fp8`, `fp8_e4m3` | float8_e4m3fn | float8_e4m3fn | qwix |
| `fp8_e5m2` | float8_e5m2 | float8_e5m2 | qwix |
| `fp8_full` | float8_e4m3fn | float8_e5m2 | qwix |
| `jax_mxfp8` | float8_e4m3fn (E8M0, block 32) | same, or `jax_mx_gradient_mode` | `jax.nn.scaled_dot_general` |
| `jax_mxfp4` | float4_e2m1fn (E8M0, block 32) | same, or `jax_mx_gradient_mode` | `jax.nn.scaled_dot_general` |

The names mean what they mean in legacy MaxText. The qwix recipes (`int4` / `int8` / `fp4` / `fp8*`)
require `use_qwix_quantization=true`: with it false, legacy trains the same config with AQT, which
m3 doesn't have, so m3 refuses rather than switching recipe. On TPU7x, XLA compiles the `int4`
matmuls with float8_e4m3fn operands, which hold every int4 value exactly.

`jax_mxfp8` and `jax_mxfp4` (`mxfp4` needs JAX >= 0.12) use qwix's interception machinery to route
the same planned projections to `jax.nn.scaled_dot_general`, with `use_qwix_quantization=false`
(the default, matching legacy `pyconfig`). Set `jax_mx_gradient_mode=mxfp8` or `mxfp4` to override
the gradient format; every contracting dimension across forward, input-gradient, and weight-gradient
GEMMs must be a multiple of the block size (32). On GPU JAX lowers `scaled_dot_general` to native
block-scaled GEMMs (cuDNN on Blackwell CUDA, `lax.scaled_dot` on ROCm); on CPU and single-chip TPU
it dequantizes before the GEMM. Multi-chip TPU is refused because `scaled_dot_general` uses JAX
`custom_partitioning`, which `libtpu` does not support (`jax-ml/jax#38196`).

Scales are dynamic (absmax for qwix, per-block E8M0 for MX). `quantization`, `quantize_router_proj`,
and `jax_mx_gradient_mode` are the legacy quantization fields m3 reads. A config that turns on a legacy knob m3 does not implement — `quantize_logits_proj`,
`quantize_mtp`, `sa_qproj_bwd_bf16`, a non-absmax calibration method, weight-gradient tiling,
block-scaled weights (`weight_block_size`), `unquantized_modules`, sparsity, batch-split — is refused rather than trained with a recipe other than the one it names;
so is `grad_dtype` other than float32 in the loop. Rather than run qwix's eager initialization pass, the transform
traces one forward pass of the training shape and requires one matmul in the recipe's dtype per
planned projection; a model with no projections under `decoder/layers` is refused, not trained
unquantized. Not yet: MoE grouped matmuls (they will join the plan through `ragged_dot`; the
Pallas executors need in-kernel quantization), fp8 attention (a kernel feature, not a qwix rule),
static scales, and weight-only quantization for serving. The legacy drivers
(`model_creation_utils.create_model`) do not apply m3 transforms yet.

## Sharding

Rule 3 end to end. A model declares sharding once, in logical axis names, at construction; a
`Sharding` strategy resolves them (optional presets such as `FSDPasDPForAttn` also match explicit
leaf weight names like `"router"` when distinguishing shared-`embed` tensors); the mesh decides
which axes are live, and nothing re-shards a parameter after it is created.

| Concern | Where | Config |
| :---- | :---- | :---- |
| Which logical axis each tensor dimension carries | the model, as `*_metadata={"out_sharding": s(name, axes)}` on every parameter and `s.constrain(x, name, axes)` on key activations | — |
| Which mesh axis a logical axis lands on | one strategy class per parallelism scheme: `core.sharding.DefaultSharding` (`fsdp` × `fsdp_transpose` × `context` × `expert` over `embed` and `ngram_vocab`, where `fsdp_transpose` is an extra FSDP factor; `fsdp` × `fsdp_transpose` × `expert` over `conv_channels`; `tensor` and `tensor_sequence` over `heads`, `kv_heads`, `mlp`, `vocab`; `context` over `length`; `context` and `tensor_sequence` over `norm_length`, using `tensor_sequence` instead of `tensor` for Megatron SP; batch over `data` × `fsdp` × `fsdp_transpose` × `expert`), `core.sharding.EPasDP` (`sharding_preset=ep_as_dp`), and `core.sharding.EPasCP` (`sharding_preset=ep_as_cp`, moving `expert` from `batch` and `conv_channels` onto `length` and `norm_length`), `core.sharding.CPasEP` (`cp_as_ep`), `core.sharding.TPasEP` (`tp_as_ep` / `tp_x_ep`), and `core.sharding.FSDPasDPForAttn` (`fsdp_as_dp_for_attn` places `"router"` on `fsdp` × `fsdp_transpose` only; `fsdp_as_dp_for_attn_no_rf` keeps the router replicated via `preserve_unsharded`; active only for `MODEL_FSDP_AS_DP_FOR_ATTN_SUPPORT` (`qwen3.8-flash-next*`, `qwen4-35b-a3b`), failing closed on dense models), plus `compound_fsdp_ep=True` / `sharding_preset=fsdp_x_ep` (compound multi-axis `experts` with `expert_embed` unsharded across `core.moe`; models not in `MODEL_SHARDING_PRESET_SUPPORT` fail closed by name; `CPasEP`/`TPasEP` multi-axis MoE execution runs cleanly while `compound_fsdp_ep=True` configures compound weight placement and sharded MoE execution raises `NotImplementedError` when it introduces active (`size > 1`) weight-only FSDP axes (unit-size FSDP runs cleanly; hoisted FSDP weight gather is not yet implemented)) | `sharding_preset` (`""` / `default`, `ep_as_cp`, `ep_as_dp`, `cp_as_ep`, `tp_as_ep`, `tp_x_ep`, `fsdp_x_ep`, `fsdp_as_dp_for_attn`, `fsdp_as_dp_for_attn_no_rf`), `compound_fsdp_ep` |
| Mesh shape | `core.sharding.mesh_from_config` → `create_mesh` | `ici_{data,fsdp,fsdp_transpose,context,tensor,tensor_sequence,expert}_parallelism`, `ici_pipeline_parallelism` (the `stage` axis), `dcn_*`, `custom_mesh` (`hybrid_ring_64x4`, `hybrid_ring_32x8`, `tpu7x_torus_yx_zcore`), `allow_split_physical_axes`, `optimize_mesh_for_tpu_v6e` |
| Pipeline parallelism over `stage` | `infra.pipeline.maybe_apply_pipeline`, a post-construction transform (below) | `num_pipeline_microbatches`, `num_pipeline_repeats`, `num_layers_per_pipeline_stage`, `pipeline_fsdp_ag_once`, ... |
| Auto vs explicit sharding | `create_mesh(explicit=)`; `constrain` and `out_sharding` dispatch on the mesh in scope | `shard_mode` (`auto`, the default, or `explicit` on models that wire `out_sharding` — `qwen3` today when `stage == 1`) |
| Input batch layout | the driver asks the strategy (`train/loop.py::batch_spec`) | — |

Parameters are placed by Flax from their metadata the moment they are created, under whatever mesh
is in scope, so single-device tests and an 8-chip run construct the same way. That placement is
declared per parameter (`core.sharding.param_metadata` sets `eager_sharding=True` next to
`out_sharding`) rather than left to Flax's process-global switch, which legacy MaxText turns off at
import (`layers/nnx_wrappers.py`) and which would otherwise leave every m3 parameter replicated
without a word. The flag is for construction only: `models.create_model` turns it off once the
model is built, because Flax rebuilds variables from their metadata (`nnx.Optimizer`'s moments, for
one) and would otherwise re-run placement, which fails with no mesh in scope. Both drivers (the m3
loop and the training engine) read placement off the arrays. The loop logs the fraction of
parameters each device holds; `100%` means replicated, which is what an unannotated model gets.

`shard_mode=explicit` builds an Explicit-typed mesh, passes explicit `out_sharding` specs to NNX
embedding gathers and linear/einsum projections, and lowers the scalar loss reduction via
`jax.sharding.auto_axes`, enabling `MaxTextTrainingEngine` ZeRO-1 optimizer state sharding on
models that implement `out_sharding` (`qwen3` today; other registered models refuse
`shard_mode=explicit` with a named error, `quantization` requires `shard_mode=auto` until upstream
`qwix` forwards `out_sharding`, and pure-DP deferred gradient reductions remain disabled on m3
because stock `nnx.RMSNorm` does not accept `reduced`-tagged scale operands).

A model with a novel axis subclasses `DefaultSharding` and delegates the rest; a driver that wants
another scheme passes `sharding=` to `create_model` (or `sharding_from_config(config)`). m3 does not
read `logical_axis_rules`: the strategy class is the rule table, typed and conflict-checked. Legacy
parallelism settings m3 does not implement (`sequence`, `context_usp_ulysses`,
`context_autoregressive`, `autoregressive`, `diloco`, `custom_mesh_and_rule*`, non-`all_gather`
`context_parallel_strategy`, and `context_parallel_load_balance=True` when `context > 1`) and mesh
axes a selected model's `Sharding` does not partition are refused with the field named rather than
ignored.

### Pipeline parallelism

A layer-stacking concern, so a transform rather than a rule (design doc: "the model defines layers;
the training infrastructure decides whether to stack them sequentially, scan them, or pipeline
them"). `mesh_from_config` sizes the `stage` axis from `ici_pipeline_parallelism` ×
`dcn_pipeline_parallelism`, and when it is larger than one `infra.pipeline.maybe_apply_pipeline`
replaces the model's `nnx.Sequential` of decoder layers with `PipelinedLayers`: the layers grouped
into stage bodies (scanned per stage under `scan_layers`), stacked on a leading `[stages]` axis
(`[repeats, stages]` for a circular pipeline) sharded over `stage`, and run with the GPipe
(`num_pipeline_repeats=1`) or circular schedule ported from legacy `layers/pipeline.py`: microbatches
flow through the stages one iteration at a time, each iteration a `jax.vmap` over the stages, with
`ppermute` shifting activations between them and per-stage buffers (`state_io`, `shift`,
`circ_storage`) carrying the microbatches. Each stage runs the model's own layer class unchanged,
and the layer's `batch` constraints apply inside the stage, so `DefaultSharding` names `stage` in no
rule. Parameter paths keep one stage body's layout under the leading axes, as legacy pipelined
checkpoints have them.

The schedule reads legacy's fields (`num_pipeline_microbatches`, `num_pipeline_repeats`,
`num_layers_per_pipeline_stage`, `pipeline_delay_activation_forwarding`, `scan_pipeline_iterations`,
`set_remat_policy_on_pipeline_iterations`) with legacy's defaults. `pipeline_fsdp_ag_once` all-gathers
the stage weights over `fsdp` and `fsdp_transpose` once before the iteration loop instead of inside
every iteration. Not yet: the per-repeat weight prefetch of legacy's `NNXCircularPipeline`
(`pipeline_fsdp_ag_per_repeat` and its `pipeline_bsw_*` options), nested stage/repeat scan/remat
knobs (`scan_layers_per_stage`, `scan_pipeline_repeats`, `set_remat_policy_on_layers_per_stage`),
pipelining only a prefix of the stack (`pipeline_parallel_layers`), stage bodies with non-parameter
state (RNG streams), and combining `stage > 1` with `shard_mode=explicit`, `context > 1`, or
`tensor_sequence > 1` — all refused with the field named. Outside the pipelined stack -- embedding,
final norm, logits -- the batch follows the `batch` rule, which does not name `stage`, so those run
replicated across the stages; giving them `stage` as data parallelism without clashing with the
per-stage `vmap` is future work.

Today `qwen3` and `qwen3_8_flash_next` are fully annotated; Qwen3-VL inherits the decoder, MLP and
embedding annotations but its hand-rolled attention and vision tower are not yet sharded;
GLM-5.3-Flash and Wan carry their own `Sharding` subclasses and mesh construction, which should
converge on `DefaultSharding` and `mesh_from_config`.

`qwen3_8_flash_next` also keeps the sequence sharded on the mesh axes the strategy gives `length`:
`context`, and `expert` under `EPasCP` (`sharding_preset=ep_as_cp`). Activations are constrained on
batch and sequence, the routed experts run per token shard (`MoEExecutor.length`), Gated DeltaNet
composes its recurrent state across sequence shards with `core/kernels.py` when every shard holds
whole chunks, and the QSA Splash kernel keeps queries on their shard while keys and values are
gathered. A sequence the shards cannot divide falls back to the gathered form. The dense QSA path,
taken beyond the index budget, is left to the partitioner. `ici_context_parallelism > 1` needs
`context_parallel_load_balance=false`, which the config check enforces for Gated DeltaNet models.

## Attention and custom kernels

Standard attention routes through a frozen `AttentionKernel` (`core/kernels.py`) resolved once at
construction via `kernels.attention_from_config(config, sharding, mesh=mesh)` (`auto`, `jax`,
`tokamax`, `splash`, or `cudnn`). Resolving logical axes to `MeshAxes` in `__init__` keeps the
descriptor static across `nnx.split`, `nnx.merge`, `jax.jit`, and layer `scan` without reading
`jax.typeof(x).sharding` at trace time.

Model-specific attention or recurrence kernels (such as block-sparse or linear/delta attention)
belong in a sibling module inside `m3/models/<family>/` rather than bloating `core/kernels.py`,
while following the same structure as `core/kernels.py` and `core/moe.py`:

* **Frozen init-time descriptor and module-level `custom_vjp`.** Resolve sharding specs once at
  construction into a frozen dataclass, place `@functools.partial(jax.custom_vjp, nondiff_argnums=...)`
  at module level rather than inside a per-call closure, and pass typed `NamedTuple` or dataclass
  bundles instead of wide untyped tuples for intermediate tiles or residuals.
* **Always-`shard_map` on multi-device meshes.** Keep the inner kernel completely shard-agnostic
  and wrap multi-device execution in `jax.shard_map` rather than mixing `shard_map` for one axis
  with inner `with_sharding_constraint` calls for others. Reuse `core/kernels.py` mesh helpers
  (`resolve_mesh_axes`, `mesh_axis_size`, `normalize_broadcast_spec`, `ensure_explicit_spec`)
  instead of bespoke Auto-only mesh wrappers so `shard_mode=auto` and `shard_mode=explicit` work
  uniformly, and fail fast on incompatible sharding layouts instead of silently dropping axes.
* **Context-parallel KV, low-KV-head GQA, and remat-saved masks.** Under sequence sharding (CP or
  `EP=CP`), prefer keeping `K, V` sharded across the `custom_vjp` boundary, gathering them inside
  forward/backward with `jax.lax.all_gather`, and reducing `(dK, dV)` with `jax.lax.psum_scatter`
  instead of saving replicated KV and emitting a backward `all-reduce` (a pattern to adopt into
  `core/kernels.py` as well). When `head_shards > num_kv_heads`, repeating `K, V` before
  head-sharding lets autodiff sum gradients cleanly. Detach non-differentiable integer
  routing/indexing subgraphs with `jax.lax.stop_gradient`, and keep `infra/remat.py` free of
  model-specific tag names (prefer a model-agnostic always-saveable tag convention when compact
  masks must survive remat).

## MoE

Routed-expert blocks (`MoEExecutor` in `core/moe.py`) share dispatch across models: routers stay
inside each model (`softmax` / `sigmoid`, top-k, routing bias, shared experts), while `moe_from_config`
resolves a static `MoEExecutor` once at model construction (`dense`, `ragged_dot`, `tokamax`, or `gmm_v2`).
Under `EP > 1` or `TP > 1`, `gmm_v2` and `tokamax` exchange tokens across experts via
`jax.lax.ragged_all_to_all` inside `jax.shard_map` so routed expert weights stay sharded across
`("experts", "expert_embed", ..., "expert_mlp")` without weight all-gathers; on CPU hosts they execute
via `jax.lax.ragged_dot` inside `shard_map`.

| `sparse_matmul` | `use_tokamax_gmm` | `use_gmm_v2`                        | `megablox` | Resolved backend                                                |
| :-------------- | :---------------- | :---------------------------------- | :--------- | :-------------------------------------------------------------- |
| `false`         | `false` / `true`  | `false` (or `use_tokamax_gmm=true`) | ignored    | `dense` (`einsum`)                                              |
| `true`          | `true`            | `true`                              | ignored    | `gmm_v2` (Tokamax GMM v2 Pallas kernel on TPU)                  |
| `true`          | `true`            | `false`                             | ignored    | `tokamax` (Tokamax v1 `ragged_dot` Pallas kernel on TPU)        |
| `true`          | `false`           | `false`                             | `false`    | `ragged_dot` (`jax.lax.ragged_dot`; requires `EP=1` and `TP=1`) |
| `true`          | `false`           | `false`                             | `true`     | **refused** (legacy Megablox kernel is not implemented in m3)   |
| any             | `false`           | `true`                              | any        | **refused** (`use_gmm_v2=true` requires `use_tokamax_gmm=true`) |

Flag resolution follows legacy precedence (`use_tokamax_gmm` + `use_gmm_v2` overrides `megablox`).
Model configs that run `MoEExecutor` on TPU (`qwen3.8-flash-next`, `qwen3.8-flash-next-mini`) set
`megablox: false`, `use_tokamax_gmm: true`, `use_gmm_v2: true` so default runs do not inherit
`base.yml`'s `megablox: true`. `use_ragged_sort=true` enables SparseCore ragged sorting on
`gmm_v2` / `tokamax` and is refused otherwise.

Unsupported legacy MoE settings and auto-filled unsharded EP/TP configs are refused by name rather
than silently ignored: `megablox=true` (without `use_tokamax_gmm=true` on `MoEExecutor` models),
`ragged_dot` with `expert > 1`, `tensor > 1`, or `-1` auto-fill on `expert`/`tensor`/`tensor_sequence`,
`use_ring_of_experts=true`, `use_random_routing=true`, non-default `eval_ragged_buffer_factor` (`!= -1.0`),
`moe_dropless_fallback` (`"step"` or `"layer"`), TE/FP8 MoE knobs (`te_moe_*`, `te_gmm_quantization`,
`use_te_grouped_gemm`, `fp8_moe*`), legacy FSDP/chunking/replication/sort/tile knobs (`moe_flat_fsdp_weights`,
`shard_exp_on_fsdp`, `shard_embed_moe_on_fsdp`, `use_2d_fsdp_sharding`, `moe_fsdp_use_two_stage_all_gather`,
`moe_wo_fsdp_on_mlp`, `num_moe_token_chunks`, `moe_use_fused_gmm3d`, `expert_replicas_per_device`,
`moe_dispatch_no_expert_sharding`, `moe_use_megatron_seq_aux_loss`, `moe_exclude_padding_from_routing`,
`float32_weight_sum=false`, `float32_gate_logits`, `moe_quantize_*`, `moe_pin_sparse_core_*`,
`use_custom_sort_vjp=false`, `merge_gating_gmm`, `ragged_sort_use_single_sparsecore`, `moe_tc_*` (except `moe_tc_ragged_3d_gmm` and `moe_tc_ragged_flatten_block_size` with `moe_ep_allgather_tc=true`), `wi_tile_*`/`wo_tile_*`),
`capacity_factor=0.0`, and `ragged_buffer_factor=0.0`.

Router gating probabilities/softmax, `MoEExecutor` combine weights, and load-balancing losses run in
`float32` (model routers own projection precision, e.g. compute `dtype` with `float32` `softmax` in Qwen3.8); grouped expert matmuls run in compute `dtype` with `float32` accumulation (`Precision.DEFAULT`
for `bfloat16`; `float32` operands currently use `HIGHEST` until precision delegation is aligned with
`matmul_precision`). Quantizing MoE grouped GEMMs (`qwix` does not intercept `gmm_v2`/`tokamax`
custom Pallas calls yet) is left for a follow-up.

## Serving with vLLM

`maxtext.inference.vllm_decode` serves an m3 model through vLLM and `tpu-inference` when run with
`use_m3_model=true`, with the flags it takes for a legacy model:

```sh
python3 -m maxtext.inference.vllm_decode src/maxtext/configs/base.yml \
    model_name=qwen3-0.6b tokenizer_path=Qwen/Qwen3-0.6B use_m3_model=true \
    load_parameters_path=<checkpoint>/0/items scan_layers=<as the checkpoint was saved> \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    ici_tensor_parallelism=4 hbm_utilization_vllm=0.5 prompt="..." use_chat_template=True
```

Serving reuses the same model classes (`modeling_*.py`) with optional external `kv_caches` and
`attention_metadata` arguments — no duplicate serving files and no `model_mode` branching. When
`kv_caches` is passed, the decoder runs its layers one by one against per-layer paged caches and
returns `(hidden_states, updated_kv_caches)` (vLLM runs `decoder.apply_output_head` separately on
sampled tokens). Each concern has one place:

| Concern | Where | Selected by |
| :---- | :---- | :---- |
| Forward pass | the family's `modeling_*.py` (accepts optional `kv_caches`, `attention_metadata`, `decoder_input_embeddings`) | `models.MODEL_VLLM_SERVING_SUPPORT` |
| Attention over the paged KV cache | `core.kernels.PagedAttentionKernel` (`tpu-inference`'s ragged paged attention), resolved by `attention_from_config`; the cache is an argument and a result, never module state | `attention` in `core.sharding.PAGED_ATTENTION_MODES` (`vllm_rpa`, `vllm_batched_rpa`) |
| Sharding on the runner's mesh | `core.sharding.ServingSharding`, matching `configs/inference/vllm.yml` for dense logical axes | `sharding_from_config` |
| Scanned checkpoints | restored into the scanned model, then split once by `infra.scan.unscan` | `scan_layers` |
| The vLLM contract (cache order, positions, logits) | `maxtext.integration.vllm` (`MaxTextForCausalLM`) | `use_m3_model` |

`configs/inference/vllm.yml` sets `attention: vllm_rpa`, which is the single switch
(`core.sharding.is_serving_config`) that selects `PagedAttentionKernel` and `ServingSharding`.
`qwen3-0.6b` is supported today; models not in [`MODEL_VLLM_SERVING_SUPPORT`](models/__init__.py) are refused by name.
Not yet supported (each fails fast): Qwen3-VL, MoE models, quantization, LoRA, padding `num_kv_heads` up to tensor
parallelism, decode context parallelism (`dcp`), and `--use_tunix`.

The adapter is installed into the environment as its own package
(`maxtext_vllm_adapter`, from `src/maxtext/integration/vllm`), so vLLM runs the installed copy:
reinstall it after changing the adapter (`install_tpu_post_train_extra_deps`, or
`uv pip install --no-deps src/maxtext/integration/vllm`).

## Invariants for the training-engine and RL path

m3 models must be drivable both by `m3/train/loop.py` and by the existing
`maxtext.training_engine.maxtext_engine` (which the RL stack targets). These invariants are load
bearing for that second driver — breaking them tends to fail silently:

| Invariant | Why |
| :---- | :---- |
| `nnx.Param` is the only trainable variable type | The engine differentiates `nnx.Param` only; other variable subclasses silently receive zero gradient |
| Do not `sow` intermediates on the engine path | Widening non-parameter state changes the state treedef across the forward pass and permanently drops the engine onto its slow path |
| Remat and scan wrappers must be path-transparent | Parameter paths feed checkpointing, HF mappings, weight sync, optimizer masks and unscan; an extra path segment breaks them, in several cases without an error |
| Auxiliary losses fold into the primary loss | Only the primary loss is differentiated; a router loss reported alongside it contributes no gradient |
| One `Mesh` object shared with the driver | Sharding whose mesh differs from the engine's is silently replaced by full replication |
| Mesh axes keep legacy's names (`data`, `fsdp`, `tensor`, `expert`) | The engine reads the data axis by name: on a mesh with no axis called `data` it declines Zero-1 (one warning) and deferred gradient all-reduce (silently) |
| No parameter sharding constraints after init | Parameters are sharded once by the initializer; re-asserting collides with the engine's deferred all-reduce and Zero-1 resharding |

## Tests

Unit tests live in `tests/unit/m3/`, integration tests in `tests/integration/m3/`. They are picked
up by the standard MaxText pytest markers and run on every PR — no workflow changes are needed to
add a test file.
