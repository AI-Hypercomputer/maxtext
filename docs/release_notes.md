<!--
 Copyright 2023-2025 Google LLC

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

# MaxText release notes

## PyPI Package

MaxText is [available in PyPI](https://pypi.org/project/maxtext/) and can be installed through pip. Please see our [MaxText Installation Guide](install_maxtext.md) for setup instructions.

## Unreleased

**Last Updated**: fa89bbd96

<!-- Add new unreleased changes below this line -->

#### Changes

##### Models

- **Muir Linear Attention Model Architecture**: Added the `muir-1.3b` model configuration, `MuirAttention` linear attention layer, `MuirDecoderLayer`, and `DecoderBlockType.MUIR` registration, delegating recurrent linear attention kernel execution (`auto`, `mosaic_tpu`, `xla_chunked`, `xla`) to upstream Tokamax ([models](https://maxtext.readthedocs.io/en/latest/reference/models.html), [muir](https://maxtext.readthedocs.io/en/latest/reference/models/muir.html), [supported models and architectures](https://maxtext.readthedocs.io/en/latest/reference/models/supported_models_and_architectures.html)).
- **Gemma 4 12B Model Architecture**: Added Gemma 4 12B (`gemma4-12b`, `gemma4_unified`) model configurations, bidirectional checkpoint conversion and shape mappings, and encoder-free multimodal tensor passthrough on Hugging Face export.
- **M3 MoE Architecture & Modular Execution**: Added `MoEConfig` to `TrainingConfig`, instantiated MoE via `MoEExecutor.from_settings` and explicit `create_model(..., moe=train_cfg.moe)`, and established per-family MoE defaults on `ModelConfig`. Added binary `gated_activation` hooks to routed MoE executors, non-gated relu^2 routed experts, pre-combine per-expert RMSNorm, opt-in VJP tangent casting, and `forced_routed_experts` router replay in `route_top_k`.
- **Qwen3.8 & DeepSeek-V4.1 Architecture Refinements**: Refactored M3 Qwen3.8 into `first_cycle + cycles` with hoisted RoPE, dense router VJP, and 128-lane hyper-connections, and sharded the DeepSeek-V4.1 Engram vocabulary table via a dedicated `engram_vocab` logical mesh axis.
- **Muse Spark Expert Parallelism & Checkpoint Conversion**: Added expert parallelism (`ici_expert_parallelism > 1`) and dropless overflow handling for `MuseSparkMoE` on multi-chip TPU topologies, along with custom TensorCore dispatch kernels (`local_ep_ragged_sort_tc`, `fused_ragged_post_expert_norm`). Added bidirectional Hugging Face checkpoint conversion (`meta-models/Muse-Spark-Open-816B-A42B`) with numerical reference parity tests.
- **DeepSeek-V4.1-Flash DSpark Speculative-Draft Model**: Added the DeepSeek-V4.1-Flash DSpark speculative-draft (`mtp.*`) model architecture (`src/maxtext/models/deepseek41.py`), bidirectional checkpoint conversion, and numerical parity tests.
- **M3 LLaMA 3 & Qwen3-MoE Model Onboarding**: Added pure Flax NNX implementations for the LLaMA 3 family (`llama3.1-8b/70b/405b`, `llama3.3-70b`) and Qwen3-MoE family (`qwen3-30b-a3b`, `qwen3-235b-a22b`, `qwen3-480b-a35b`) under `src/maxtext/m3/models/` with `MODEL_GARDEN_REGISTRY` presets and numerical parity tests. Added parameter and activation sharding annotations for Qwen3.8-Flash-Next with the `EPasCP` strategy, reorganized GLM-5.3-Flash sharding and packing validation, and registered fallback `WeightedMetric` as a JAX pytree.
- **Muse-Spark-Open-816B-A42B Architecture**: Added the `muse-spark-816b-a42b` text model backbone (`src/maxtext/models/muse_spark.py`) with hybrid gated GQA attention, sliding-window and global attention schedules, bottlenecked sparse MoE with `MoEBiasVar` routing bias correction, custom RMSNorms, temperature-scaled residual gates, 62-layer scanned block layout, compact bfloat16 activation saving via custom VJPs, and Muon optimizer exclusions.
- **M3 DeepSeek-V3 Model**: Added the pure Flax NNX DeepSeek-V3 model implementation (`modeling_deepseek_v3.py`) to MaxText-M3 (`src/maxtext/m3/models/deepseek_v3/`).
- **DeepSeek-V4.1 Backbone Precision & Scan Remat**: Added configurable `gate_matmul_precision` to maintain float32 gate logits, FP8/FP4 straight-through activation quantization, host float64 YaRN RoPE inverse frequency verification, packed segment and right-padded sequence isolation, and shared per-layer scan remat helpers for DeepSeek-V4.1.

##### Pre-Training

- **Threaded Streaming DiLoCo Trainer**: Added the multi-threaded non-SPMD streaming DiLoCo trainer (`enable_threaded_diloco`), running separate host threads per replica slice in Pathways with asynchronous in-process fragment transport, outer Nesterov synchronization across colocated CPU devices, and unrolled `DiLoCoTrainState.step` to prevent step-1 XLA recompilation.
- **Fine-Grained N:M Weight Sparsity & FP8 QAT Modes**: Added opt-in W8A8 FP8 fake quantization (`weight_sparsity_fp8_qat` and `weight_sparsity_fp8_qat_rounding`) to weight-only N:M sparsity in `quantizations.py` and `moe.py` supporting `convert`, `emulated`, and `barrier` rounding modes. Added granular sparsity configurations including `weight_sparsity_experts_only_layers` for MoE models and `weight_sparsity_mlp_layers`/`weight_sparsity_attn_layers` for per-submodule sparsity, while excluding Per-Layer Embedding (PLE) adapters from sparsity masks during training, initialization, and Hugging Face export.
- **GPU & TPU Attention Acceleration**: Added `use_te_dsa` for TransformerEngine DeepSeek-V4 attention kernels on GPU, switched packed synthetic data in `cudnn_flash_te` to THD layout, added VPU-native FP32 Pallas TPU kernels for HY4 Identity Hyper-Connections (iHC), and supported packed `segment_ids` in M3 GatedDeltaNet kernels.
- **MLA/CSA Communication & DSA Matmul Optimizations**: Eliminated tensor-parallel head all-gathers in Multi-Head Latent Attention (MLA) and Compressed Sparse Attention (CSA) head chunking via grouped carry, and optimized Dynamic Sparse Attention (DSA) IndexShare mask reconstruction using 2D KV-tile MXU matmuls ([glm5](https://maxtext.readthedocs.io/en/latest/reference/models/glm5.html)).
- **Splash Attention Quantization Modes & Per-Matmul Overrides**: Added `SplashQuantMode`, `sa_quant_mode`, and granular per-matmul quantization flags (`sa_fwd_qk_quant_mode`, `sa_fwd_pv_quant_mode`, `sa_bwd_dp_quant_mode`, `sa_bwd_dv_quant_mode`, `sa_bwd_dq_quant_mode`, `sa_bwd_dk_quant_mode`) wired through `AttentionOp` (`SplashQuantConfig`).
- **MLA Hybrid Ulysses FP8 Communication & Splash Attention dQ Ring Buffering**: Added opt-in FP8 O/dO/dQ All-to-All quantization (`mla_ulysses_quantize_out_a2a`) for MLA-Aware Hybrid Ulysses to halve ICI resharding bandwidth, and set default `dq_reduction_steps=3` for MLA Tokamax Splash attention to eliminate unreduced float32 dQ buffer allocations at long sequence lengths.
- **MLA & CSA Indexer Rematerialization Optimizations**: Supported saving the normalized CSA indexer loss teacher on device (`indexer_teacher=device`) to avoid costly recomputation during backward passes, and enabled direct integer top-k index saving and scattering in `Indexer.generate_mask` under custom remat to eliminate mask divergence from floating-point rounding drift.
- **MQA KV-Head Replication in Flash Attention**: Enabled Multi-Query Attention (MQA) with single KV heads across tensor-parallel meshes by replicating the KV-head axis across Flash Attention, KV projection kernels, activation constraints, and prefill/decode KV caches.
- **DiLoCo Unconstrained PartitionSpec Handling**: Handled `PartitionSpec.UNCONSTRAINED` sentinels in `FragmentTransfer` during DiLoCo distributed training, preserving shard-local concrete mesh axes, live parameter shardings, and buffer donation.
- **N:M Sparsity-Aware Training & Checkpoint Export**: Added end-to-end support for weight-only N:M fine-grained sparsity via `WeightSparsityProvider` and `NMSparsityRule` (`src/maxtext/utils/sparsity_utils.py`), featuring axis-aware magnitude sparsification with top-k mask recomputation in backward passes, MoE expert kernel masking, init-time student pruning, and N:M mask preservation during Hugging Face checkpoint export.
- **MLA-Aware Hybrid Ulysses Context Parallelism**: Added opt-in `mla_hybrid_ulysses` context parallelism for Multi-Head Latent Attention (MLA), all-gathering compact KV latents and shared RoPE keys over the context axis while keeping `wkv_b` projections and attention execution head-sharded without full K/V replication.
- **M3 Qwen3.8 QSA Block-Sparse FlashAttention**: Added tiled block-sparse FlashAttention with online softmax, LSE custom VJP, and 32-bit packed block bitmap masks (`pack_qsa_block_mask_32bit`) for Qwen Sparse Attention (QSA) in MaxText-M3 (`src/maxtext/m3/models/qwen3_8_flash_next/block_sparse_attention.py`), centralizing QSA savepoints in M3 remat management.
- **Attention Sinks in Block-Masked Flash Attention & CP Indexer**: Added attention sinks support to short- and long-sequence block-masked flash attention kernels and the context-parallel indexer path, enabling models with learnable sinks (such as Hy4) to run under all-gather context parallelism.

##### Post-Training

- **Weight Conversion Planning & Execution Graph**: Added the weight conversion planner (`src/maxtext/weights/plan.py`), featuring core graph composition, plan types (`Plan`, `PlanGroup`, `PlanStage`), directional layout rule inversion, coverage validation, tie handling, constant synthesis, 2D-expert bridge planning, temporary node (`__tmp__:*`) fusion, scanned-source coalescing, and chunking. Added protocol dtype alias normalization, manifest validation, and checked JAX x64 dtype narrowing before casting and FP8 quantization.
- **vLLM Rollout Architecture & Layouts**: Added serving `Topology`, RL dtype policies, and modular rollout layouts (`maxtext` and interim `vllm_torchax`) to support RL training workflows, and enabled streaming scanned MaxText checkpoints into the vLLM adapter.
- **FP8 Rollout Parity & Serving Acceleration**: Added FP8 trainer and rollout logprob parity for Qwen3.5 RL, enabled FP8 KV cache support in `Attention.forward_serve_vllm`, and added a non-MoE FP8 `DenseGeneral` serving fast path with W8A16 support.
- **Distillation Memory Offload & Step Scheduling**: Added `distill_offload_unshared_teacher_params` to offload unshared teacher weights to pinned host memory during online distillation, fixed unscanned host offload barrier ordering and parameter passing in `nnx_decoders.py`, and added `block_boundary_activations` feature distillation capture to `_apply_gemma4_small_layers`. Added `distill_checkpoint_steps` with Orbax `SpecificStepsPolicy`, `distill_donate_model` buffer donation, `distill_skip_grad_norm`, and shared runtime/checkpointing CLI flag forwarding to the teacher config.
- **Weight Planner Rules API & Qwen 3.5 Weight Conversion**: Added the weight rules compiler and specification system (`src/maxtext/weights/`), introducing `Family`, `ModelSpec`, typed conversion steps and rules (`src/maxtext/weights/rules/`), layout scan rules, op inversion, simplification, and manifest validation (`src_rule` compiler). Added Qwen 3.5 text and vision tower weight conversion rules with reference parity tests and public rules API exports.
- **Offline GRPO Distillation**: Added offline GRPO configuration, PPO-clip surrogate loss, teacher KL anchoring, positive-only KL masking, sequence-level length normalization, negative-advantage tail shaping, and step-0 reference log-prob batch caching with host-side resume alignment.
- **Memory-Efficient & Fused LM Head Distillation**: Added `distill_fused_lm_head` and `distill_lm_head_chunks` to evaluate student and teacher logit projections in rematerialized sequence chunks, avoiding full-vocabulary `[B, S, V]` tensor materialization. Supported integer label masking, chunked KL evaluation, and bidirectional/reverse KL mixing (`distill_reverse_kl_weight`).
- **Selective Parameter Distillation & Frozen Weight Sharing**: Supported partial student layer distillation (`student_params_to_update`) by isolating trainable `nnx.Param` leaves, aliasing frozen student weights directly to identical teacher weights in HBM (`distill_share_frozen_teacher_weights`), and introducing `remat_unscanned_layers_with_scan` for unscanned layer rematerialization.
- **Distillation Checkpointing & KL Early Stopping**: Supported trainable-only (`distill_save_trainable_params_only`) and optimizer-free (`distill_skip_optimizer_checkpoint`) distillation checkpoints in `MaxTextCheckpointManager` with iterator alignment on resume, and introduced KL early stopping monitors (`distill_kl_early_stop_*`) to halt distillation cleanly when KL divergence plateaus.
- **vLLM Adapter Enhancements & M3 Serving**: Added support for serving M3 Flax NNX models through `vllm_decode` (starting with Qwen3-0.6B), supported Qwen3.5 GatedDeltaNet (GDN) speculative decoding and Multi-Token Prediction (MTP), pure-recurrent (zero-attention) models, and tiny configurations in the vLLM adapter. Added rollout mesh-shape ICI alignment in `WeightConverter` and bumped post-training `tpu-inference`, `vLLM`, JAX, and Optax dependency pins.
- **RL Training & Tunix Integration**: Migrated MaxText to updated Tunix module paths with a bumped Tunix pin, and forwarded continuous profiling options in the RL trainer configuration.
- **Weight Planner Protocol Ops & Error Categories**: Added protocol tensor operations with validation and execution (`src/maxtext/weights/ops.py`), along with `PlanError` error categories for rule, sharding, FP8 block, and dtype failures (`src/maxtext/weights/errors.py`) in the weight planner package.
- **vLLM Shared Layout & Dictionary Helpers**: Extracted `MoEFusedLayout` and `_as_dict` into `convert_utils` (`src/maxtext/integration/vllm/convert_utils.py`) for shared use across vLLM rollout and weight conversion modules.
- **vLLM Native JAX Hybrid Model Serving**: Integrated `MaxTextForCausalLM` with native `tpu-inference` JAX hybrid model hooks for serving hybrid attention and recurrent (Mamba/GDN) models in vLLM with prefix caching support.

##### Multimodal

- **M3 Multimodal Diffusion (LingBot-VA & Wan 2.2 S2V 14B)**: Brought up LingBot-VA (`robbyant/lingbot-va-base`) vision-audio inference and Wan 2.2 S2V 14B speech-to-video generation in MaxText-M3.
- **DeepSeek-V4.1 Multimodal Sharding & Forced Routing**: Added batch sharding for image, `image_masks`, and `image_grids` inputs across static and dynamic vision grid configurations in `SyntheticDataIterator`, added opt-in `log_moe_dropped_frac` telemetry in `RoutedMoE`, and enabled forced routing support for `DecoderBlockType.DEEPSEEK41`.
- **DeepSeek-V4.1-Flash Multimodal Vision Tower & Routing**: Added the DeepSeek-V4.1-Flash multimodal vision tower (`deepseek41_vision.py`), dynamic-resolution patch grids and Grain/HF image preprocessing (`processor_deepseek41.py`), decoder image-embedding merge, engram image-span masking, MoE `bias_vl` routing, vision TFLOPs calculations, and bidirectional SafeTensors and Orbax checkpoint conversion.
- **Multimodal SFT on Synthetic Data & Gemma4 Vision FLOPs**: Enabled multimodal SFT training on synthetic data (`dataset_type=synthetic`) using `vision_sft_preprocessing_pipeline`, and added Gemma4 vision encoder FLOP counting in `calculate_vision_encoder_tflops` ([multimodal](https://maxtext.readthedocs.io/en/latest/tutorials/posttraining/multimodal.html)).

##### Performance

- **Megablox `gmm_v2` Dynamic Tiling on High-VMEM TPUs**: Raised the base Megablox `gmm_v2` tile height (`tile_m`) from 128 to 256 on TPU targets with at least 128 MiB VMEM and faster native FP8 throughput to boost MXU utilization across BF16 and FP8 combinations, while capping candidate tiles at 256 to maintain parity with upstream Tokamax.
- **Upstream Tokamax Attention & MoE Migration**: Migrated M3 and Muse Spark `gmm_v2` and `tgmm_v2` implementations and heuristic tiling (`use_gmm_v2_heuristic_tiling`) to upstream Tokamax, unified M3 Splash Attention on upstream Tokamax, and exposed Tokamax Splash `dq_accum_float32` via `sa_dq_accum_float32`.
- **Generalized Batch-Split Overlap & GPU Bring-Up**: Completed GPU bring-up for generalized batch-split training, added support for TransformerEngine NCCL-EP MoE and FP8 dense prefetch, and enabled ragged all-to-all dispatch and combine collectives with GPU communication optimizations ([batch split](https://maxtext.readthedocs.io/en/latest/guides/optimization/batch_split.html)).
- **FSDP Prefetch Transformations & Zero-Copy FP8 MoE**: Modularized FSDP prefetch collective, mesh, reduce-scatter, DCN all-reduce, and VJP layout helpers into `fsdp_prefetch_common`. Enabled end-to-end zero-copy FP8 MoE weight passthrough for `moe_use_fused_gmm3d`, and transitively propagated per-core `done_slots` capacity caps in the FSDP prefetch scheduling transform.
- **MoE EP Ragged All-to-All & Permutation Optimizations**: Optimized expert-parallel `ragged_all_to_all` with rank-3 (8, 128) tiling, uninitialized buffer allocation, and custom VJP, and eliminated `jnp.repeat` in token permutation and backward `argsort` in unpermutation.
- **M3 Remat Savepoints & Pinned-Host Embedding Offload**: Added fine-grained MoE, GatedDeltaNet (GDN), and Qwen Sparse Attention (QSA) rematerialization savepoints, selective-layer `disp_ep` communication tags, and inverse-permutation backward passes. Added intra-chunk `remat_chunks` checkpointing for Qwen3.8 GDN, and added selective pinned-host memory offload for large M3 embedding tables.
- **Optimizer Enhancements (Muon for GLM-5 & Idle-Aware Adam)**: Enabled Muon optimizer support for GLM-5, and added opt-in `moe_expert_idle_aware_update` in `adam_pax_low_memory` for idle-expert-aware momentum, row-RMS damping, and Kahan residual compensation on 3D routed MoE expert weights.
- **On-Device Batch Resharding & Stateless Qwix Optimization**: Resharded device-resident input batches on device via cached identity JIT instead of routing through host memory on single-host runs with context or tensor parallelism, and set `skip_nnx_init=True` to accelerate stateless Qwix quantization initialization.
- **Custom Meshes & Compound FSDPxEP Presets**: Added compound `FSDPxEP` presets, `EPasDP` and `EPasCP` execution strategies, and config aliases, along with `cp-as-ep-dualcore.yml` custom mesh and axis rules for TPU7x dual-core CP=EP execution.
- **Tokamax MoE Kernel Epilogue Fusions & Fused 3D GMM Enhancements**: Added `moe_gmm_fusion_mode` to fuse MoE SwiGLU forward/backward elementwise operations and Ring-of-Experts router-weight gradients into Tokamax `gmm_v2` multi-output epilogues. Added `wi_tile_fwd_rhs_buffer_count` to fit full-width up-projections into VMEM, `moe_transpose_wo_drhs` for sublane-aligned FSDP reduce-scatter, Ring-of-Experts expert parallelism (`EP > 1`) in `moe_use_fused_gmm3d`, and explicit-tile plain 2D GMM/TGMM v2 routing through upstream Tokamax.
- **MoE Bias & Dispatch MXU Optimizations**: Replaced token gather/scatter with MXU one-hot projections in `RoutedMoE.transform_bias` to eliminate memory-heavy scatter fusions and reduce peak HBM, and eliminated `slot_rows` materialization, scatter-add, and backward argsort in M3 `MoEExecutor`.
- **Generalized Batch-Split Scheduling for Scanned MoE**: Added generalized two-microbatch interleaved scheduling (`enable_batch_split`) to overlap SparseCore Expert-Parallel (EP) dispatch/combine collectives with TensorCore attention and routed-expert GEMM compute during scanned MoE training, featuring automatic `RoutedMoE` boundary partitioning from layer jaxprs for homogeneous and inhomogeneous MoE architectures ([optimization](https://maxtext.readthedocs.io/en/latest/guides/optimization.html), [batch split](https://maxtext.readthedocs.io/en/latest/guides/optimization/batch_split.html)).
- **FP4 4-Bit MoE Quantization & Dynamic Weight Conversion**: Supported 4-bit FP4 (`float4_e2m1fn`) routed-expert weights for MoE inference, fake-quant training (`moe_quant_dtype`, `moe_fake_quant_dtype`), and dynamic per-channel / K-block quantization in `WeightConverter`.
- **TransformerEngine MoE & Quantized Operand Rematerialization**: Allowed standalone TransformerEngine MoE blocks (`te_moe_block`) without global TE quantization (`quantization=""`), added the `te_quantized_operands` remat knob to keep or offload TE GEMM operands under custom remat policies, and removed obsolete validators rejecting DeepSeek-V4 MoE routing with TE blocks.
- **Device-Resident Optimizer HBM Budget**: Added `optimizer_device_resident_gib` to deterministically retain the largest optimizer state leaves in high-bandwidth memory (HBM) up to a configured gigabyte budget while offloading remaining leaves to pinned host memory when `optimizer_memory_host_offload=True`.
- **Kimi-K3 Per-Head Muon & Scanned QK-Clip**: Added Per-Head Muon optimizer support for Kimi-K3 with output-chunk splitting for MLA `wkv_b` and flat KDA projection heads, batched TP-sharded Newton-Schulz iterations, and preserved layer-scan axes in `qk_clip_utils` to support QK-Clip on scanned MLA layers.
- **DeepSeek-V4 O-LoRA Sharding**: Added `o_lora_up_proj` logical axis rules across `base.yml`, `DEFAULT_LOGICAL_AXIS_RULES`, and all custom mesh configurations, resolving un-sharded parameter replication and saving ~13 GiB peak HBM per device on multi-device runs ([custom mesh and rule](https://maxtext.readthedocs.io/en/latest/guides/optimization/custom_mesh_and_rule.html)).
- **Separate mHC Axis Contraction**: Added `mhc_split_axis_contraction` to contract manifold-constrained hyper-connection (mHC) rate and embedding axes separately, eliminating tensor-parallel all-gather communication and speeding up step time by ~1.13x.
- **Physical TPU Ring Mesh Layout**: Added `mesh_ring_axis` to tile 2D TPU slices into `(ring/2)x2` blocks ordered as cyclic rings, ensuring ring collectives traverse single physical ICI links on slices lacking wraparound hardware links.
- **Experimental MPMD Pipeline Parallelism**: Introduced the experimental MPMD pure-JAX pipeline-parallel training framework (`src/maxtext/experimental/mpmd/jax/`), adding pipeline schedule specifications (GPipe, 1F1B, interleaved, ZB-H1, ZB-H2), backward split into input-gradient and weight-gradient phases for zero-bubble scheduling, and schedule simulation.
- **Untrainable Parameter Support**: Introduced `UntrainableParam` for model weights that are permanently frozen and excluded from optimizer tracking.
- **Low-Memory bf16 Adam Optimizer**: Added `opt_type=adam_pax_low_memory`, a memory-efficient bf16 Adam variant maintaining a single RMS-normalized moment estimate, with configurable `bf16_update_rounding` (nearest, Kahan-compensated, or stochastic) and `moe_expert_lr_multiplier` for routed MoE expert weights.
- **Cross-Layer Static FP8 Weight QAG in FSDP Prefetch**: Supported pre-all-gather static FP8 weight quantization (`prefetch_fsdp_fp8_weights`) and zero-copy `float8_e4m3fn` scan carry in `fsdp_prefetch` to halve ICI all-gather bandwidth and fold in-layer static FP8 matmuls.
- **Pipelined Input Prefetching in FSDP Backward**: Pipelined offloaded layer and sub-layer input host-to-device transfers one step ahead in homogeneous and inhomogeneous `fsdp_prefetch` backward passes to overlap host-to-device memory copies with backward recomputation.
- **M3 Host Offloading & Telemetry**: Added transparent host-offloaded optimizer state initialization directly into pinned host shardings (`src/maxtext/m3/infra/offload.py`), runtime TPU HBM memory telemetry and reporting (`src/maxtext/utils/memory_report.py`), host float64 RoPE `inv_freq` precomputation for Qwen3.8, and Qwen3-VL vision FLOP accounting.
- **Backward Reduce-Scatter for FSDP-Sharded RoutedMoE**: Enabled backward reduce-scatter for FSDP-sharded `RoutedMoE` weights to overlap gradient communication with backward computation ([moe configuration](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html)).
- **Fractional Batch Microbatch Sizing for Gradient Accumulation**: Optimized `calculate_global_batch_sizes` for fractional batches (`per_device_batch_size < 1`) with in-step gradient accumulation, eliminating unnecessary padding rows, reducing host batch-loading latency and memory footprint, and preventing dropped samples on real datasets.
- **M3 Pipeline Parallelism**: Added pipeline parallelism infrastructure to MaxText-M3 (`src/maxtext/m3/infra/pipeline.py`), including pipeline stage partitioning, forward and backward communication schedules, and sharding integration.

##### Checkpointing / Goodput

- **Orbax Partial Restore & Buffer Concurrency Caps**: Supported `ocp.args.PyTreeRestore(..., partial_restore=True)` in `from_pretrained` for checkpoints containing PyTree `_METADATA` files to safely skip extra keys absent from the model tree, and capped Orbax save buffers in `to_maxtext` via `checkpoint_storage_concurrent_gb` to prevent host memory exhaustion during checkpoint conversion.
- **Elastic IterDataset Checkpointing & Virtual-Shard Mixtures**: Added per-shard data checkpointing (`shard_state_<k>.json`) and virtual-shard `IterDataset` construction for Grain's `ElasticIterator`, enabling elastic training across host resizes with sequence packing and dataset mixtures ([data input grain](https://maxtext.readthedocs.io/en/latest/guides/data_input_pipeline/data_input_grain.html), [run maxtext elastic training](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_elastic_training.html)). Supported constant global batch modes over `IterDataset` and updated `grain-nightly>=0.2.20.1.dev20261210` to support dynamic named mixtures across restarts.
- **Dynamic SafeTensors Documentation & Caching**: Restructured and expanded the `safetensors_dynamic` guide around common user workflows, stripped trailing slashes from Hub cache paths, and synchronized sibling checkpointing documentation ([gcs checkpointing](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/gcs_checkpointing.html), [safetensors dynamic](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/safetensors_dynamic.html)).

##### Usability

- **M3 Unified Config, Training Loop & Zero-YAML CLI**: Supported native (`ModelConfig`, `TrainingConfig`) execution with a zero-YAML CLI in the M3 training loop, wired `TrainingConfig.data` directly to MaxText data loaders, added training engine and AOT flags to `TrainingConfig`, and wired LLaMA 3, Qwen3-MoE, DeepSeek-V3, and Qwen3.8-Flash-Next to `ModelConfig` presets with derived capabilities.
- **DeepSeek-V4.1-Flash User Guide & Model Documentation**: Added comprehensive DeepSeek-V4.1-Flash documentation, user guide, and model table entries ([supported models and architectures](https://maxtext.readthedocs.io/en/latest/reference/models/supported_models_and_architectures.html)).
- **Zero-Dependency HLO Audit Tool & Overlap Reporting**: Added the standalone `maxtext.utils.hlo_audit` CLI for ahead-of-time (AOT) HBM memory footprint and collective communication auditing, along with collective scheduling overlap reporting to measure exposed versus hidden communication.
- **M3 Configuration Hierarchy, Presets & CLI Bridge**: Unified configuration architecture across all MaxText-M3 model families, wiring native `ModelConfig` subclasses, `MODEL_GARDEN_REGISTRY` presets (including DeepSeek-V3 and Qwen3.8-Flash-Next-Mini), and deriving `MODEL_REGISTRY` and supported mesh axes directly from model presets. Added a zero-YAML CLI parser and `from_pyconfig` bridge for `ModelConfig` and `TrainingConfig`, and supported nested YAML schemas for M3 diffusion models (`wan.yml`).
- **Multi-Controller ArrayRecord Shard Counting**: Optimized multi-host ArrayRecord dataset startup (`colocated_python_data_input=False`) by distributing file count operations across loading hosts and sharing int64 counts via process all-gather, eliminating redundant file opens across hosts ([data input grain](https://maxtext.readthedocs.io/en/latest/guides/data_input_pipeline/data_input_grain.html)).
- **Dependency Updates**: Raised the `filelock` dependency floor to 4.3.0 in MaxText dependency lock files.
- **Cloud Storage Paths for Grain Mixture Configs**: Supported reading `grain_train_mixture_config_path` from Google Cloud Storage (`gs://`) paths via `etils.epath`, allowing colocated Pathways worker sidecars to load dataset mixture configurations directly without local filesystem mounts ([data input grain](https://maxtext.readthedocs.io/en/latest/guides/data_input_pipeline/data_input_grain.html)).
- **M3 Canonical Attention & Kernel Documentation**: Documented canonical attention conventions and custom kernel patterns in `src/maxtext/m3/README.md`.
- **TPU Post-Training Dependency Floor Updates**: Raised `opentelemetry-api` (>=1.45.2), `opentelemetry-sdk` (>=1.45.2), and `tornado` (>=6.6.1) CVE version floors in the TPU post-training dependency lock.
- **M3 Configuration Hierarchy & Model Registry**: Introduced base `ModelConfig`, model registry (`src/maxtext/m3/models/registry.py`), and unified `TrainingConfig` (`src/maxtext/m3/configs/training_config.py`) in MaxText-M3, modularizing configuration components in `components.py`.

#### Bug Fixes

- Fixed the FP8 path of `quantize_weight_per_channel` and weight planner `quantize_fp8` to be byte-identical to `vllm-torchtpu` by matching float32 upcasting, unfloored scaling, and reciprocal multiplication.
- Fixed PGLE profiler monkey-patching in the GPU collective overlap pass to be signature-agnostic, accepting variable arguments across JAX profiler versions.
- Fixed M3 DeepSeek-V3 sigmoid routing to honor `norm_topk_prob`, preventing routing weight divergence from Hugging Face when normalization is disabled.
- Fixed post-softmax probability leakage in dense Qwen3.8 sparse attention by zeroing padded query probabilities before value contraction, eliminating backward gradient leakage.
- Fixed Muon optimizer mask resolution and scan metadata stamping (`nnx.PARTITION_NAME: "layers"`, `param_scan_axis: 0`) for M3 models.
- Fixed TPU7x SparseCore FSDP prefetch asymmetry and per-core FIFO tracking under generalized batch-split training ([batch split](https://maxtext.readthedocs.io/en/latest/guides/optimization/batch_split.html)).
- Fixed Transformer Engine Dense FSDP parameter sharding under pure expert parallelism configurations.
- Fixed `uint32` integer underflow during delayed-apply calculations and added schedule validation in streaming DiLoCo.
- Fixed 16x read amplification when restoring flat MoE `wo` projection weights during checkpoint loading.
- Fixed load-balanced `all_gather` context parallelism rejecting Splash Attention quantization modes (`sa_*_quant_mode`) by properly aligning KV quantized tensors and scales with restored contiguous token ordering.
- Fixed SFT and DPO trainers crashing on multi-host runs when `enable_checkpointing=false` by skipping Tunix checkpoint root directory initialization.
- Fixed optimizer weight decay being erroneously applied to frozen vision and audio encoders.
- Fixed TensorStore domain mismatch crashes during `from_pretrained` PyTree restores by passing stored shapes during replicated fallback for unaligned KV heads.
- Fixed `IndexError` in `FragmentedTreeManipulator.create` during DiLoCo training by checking leaf rank against `param_scan_axis` before indexing dimensions.
- Fixed unconditional `nnx.Intermediate` retention causing graph mutation during distillation cached partials, and resolved multi-host optimizer resharding crashes in `train_distill` by resharding mismatched arrays on device and treating `optax.MaskedNode` as leaves.
- Fixed `qwen3-4b-thinking-2507` Hugging Face export configuration reusing base Qwen3-4B parameters by providing dedicated configuration with correct `rope_theta` (5000000) and `max_position_embeddings` (262144).
- Fixed `vllm_decode` continuing past `<end_of_turn>` up to `max_tokens` for Gemma and other models by passing all EOS IDs from the generation config into `SamplingParams.stop_token_ids`.
- Fixed private `jax._src.core.ShardingTypeError` imports in `batch_split_auto` by matching exception class names across the MRO.
- Fixed unexpected cross-shard collectives and memory spikes in NNX vocabulary tiling by keeping batch-sharded `hidden_states` shard-local when chunking, using strided batch-sharded vocab tiles in GLM-5 tiled cross-entropy, and adding `activation_embed_and_logits_batch_sequence` logical axis rules to DeepSeek-V3 configs.
- Fixed precision loss and cotangent dtype mismatch errors in splash attention backward passes by reducing the sinks gradient in float32 before casting to the sinks dtype.
- Fixed multi-process checkpoint restore hangs and `ValueError` file mismatch crashes when resuming fractional batch training (`per_device_batch_size < 1`) where only a subset of hosts load real Grain data.
- Fixed pytree structure errors and `PartitionSpec` mismatches when Tunix shards optimizer state for models with `UntrainableParam` frozen weights (such as Gemma 4 RL).
- Fixed SIGBUS crashes from shared memory exhaustion and disk full errors in `sft_multimodal_gemma3_demo.ipynb` by configuring in-process Grain workers and saving only final bfloat16 checkpoints.
- Fixed severe accuracy degradation in Qwen3-VL under the MaxText vLLM adapter by properly computing 3D MRoPE positions for multimodal tokens and propagating deepstack visual features into the decoder.
- Fixed unexpected data loading and checkpoint exceptions being masked as elastic restart events or graceful completion, ensuring jobs fail immediately on fatal errors.
- Fixed Grain `ElasticIterator` checkpoint restore failures across topology resizes by unifying state serialization across padded and unpadded iterators into a shared checkpoint file.
- Fixed OmegaConf CLI parsing errors for bracketed regex patterns in `student_params_to_update` and enabled clearing YAML-configured checkpoint paths by passing empty CLI overrides ([safetensors dynamic](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/safetensors_dynamic.html)).
- Matched Qwix zero and subnormal scale guards in `quantize_with_amax`, preventing tiny normal channels from erroneously quantizing to zero.
- Fixed tuple-unpacking errors and index drift in `RoutedMoE.sparse_matmul` by normalizing returns to a 3-tuple across batch-split paths and introducing `SparseMatmulArgs` schema for positional arguments.
- Fixed non-contiguous array slicing in Grain `shift_left` by returning C-contiguous arrays for shared-memory transfers.
- Fixed post-training evaluation `KeyError` crashes (`eval/avg_moe_lb_loss` and `eval/avg_mtp_loss`) in `MetricLogger` for MoE and MTP models during SFT/DPO runs.
- Fixed corrupted outputs, gradients, and shard divisibility errors under Tokamax all-gather context parallelism by replicating `partial_mask_blocks` in the kernel's manual sharding spec.
- Prevented `0/0` NaN gradients caused by rematerialization rounding drift in dot-product attention softmax by stopping gradients through `local_max`.
- Fixed DeepSeek-V3.2 decode failures and empty attention mask slicing in `Indexer` during autoregressive decoding, and resolved Hugging Face tokenizer empty token authentication headers when `HF_TOKEN` is unset.
- Fixed in-place mutation of caller configuration dictionaries in `generate_maxtext_config` and resolved Pydantic `PathStr` validation errors when using `load_format="dummy"`.
- Fixed `skip_step_on_spikes` dtype mismatch for inner optimizers whose updates differ from gradient dtypes by constructing skipped zeros in the inner update dtypes so both `jax.lax.cond` branches agree.
- Fixed NNX layerwise quantization for MoE models across `RoutedMoE` and quantized layer wrappers.
- Fixed silent dropping of `indexer_losses` and indexer gradients under `prefetch_fsdp_weights=True` for scanned MLA/CSA models by subclassing `indexer_losses` from `nnx.Intermediate`.
- Fixed checkpoint and Hugging Face conversion gaps for MoE and VLM models, including float32 precision preservation for Muse Spark router weights, composite scanned tensor splitting for `gate_up_proj`, `AutoModelForImageTextToText` fallback to retain `lm_head`, mirroring non-Param variables (`MoEBiasVar`) in params-only checkpoints, and validating target trees in `from_pretrained`.

#### Deprecations

- Removed unused `abstract_engine` module from `training_engine`, allowing post-training engines to inherit directly from Tunix abstractions and `engine_types`.
- Removed legacy `Glm5Config` and `glm5_3_flash_config.py` in favor of running `Glm5Model` directly on unified `Glm5ModelConfig` and `MoEConfig`.
- Removed deprecated `experimental_sa_quant_q_fp8` and `experimental_sa_quant_k_fp8` flags and legacy Q/K FP8 attention quantization plumbing in favor of `sa_quant_mode` and per-matmul flags (`sa_*_quant_mode`).
- Renamed `max_seq_token_per_tpu` configuration flag to `max_seq_tokens_per_device` (retaining `max_seq_token_per_tpu` as a deprecated alias) to align with accelerator-agnostic naming in Tunix and bumped `google-tunix>=0.1.8` ([rl gemma4 e2b](https://maxtext.readthedocs.io/en/latest/tutorials/posttraining/rl_gemma4_e2b.html)).
- Removed standalone M3-only model YAML files (`glm5.3-flash.yml`, `granite-3.0-1b-a400m.yml`, `qwen3.8-flash-next.yml`) now resolved dynamically through `MODEL_GARDEN_REGISTRY` presets.
- Removed the hardcoded `MODEL_NAME_TO_PIPELINE` registry in `sample.py` in favor of dynamic `pipeline_class` specification in diffusion YAML configs.

## Releases

### v0.2.7

#### Changes

##### Models

- **DeepSeek-V4.1-Flash (Text) Architecture**: Added the DeepSeek-V4.1-Flash text backbone (`deepseek4.1-flash.yml` and `deepseek4.1-flash-mini.yml`) featuring 4-stream hyper-connections (`hc=4`), dedicated attention and Engram layers, HuggingFace parameter mappings, and on-the-fly FP8/FP4 checkpoint loading.
- **Wan 2.1 I2V 14B 480P Architecture**: Brought up the Wan 2.1 I2V 14B 480P image-to-video model (`wan2.1-i2v-14b-480p.yml`) in MaxText-M3, adding `image_encoder_wan.py` alongside checkpoint conversion and pipeline updates.
- **GLM-5.2 and GLM-5.1 Architecture & Native IndexShare**: Onboarded the 744B (78-layer: 3 dense + 75 MoE) GLM-5.1 and GLM-5.2 model architectures (`GlmMoeDsaForCausalLM`, `DecoderBlockType.GLM5`) with cross-layer Multi-Head Latent Attention (MLA) IndexShare (`use_index_share`, `index_share_pattern`, `prune_shared_indexers`), multi-layer KL distillation for donor indexers, `MoEBiasVar` routed bias tracking, bidirectional HuggingFace SafeTensors and Orbax checkpoint conversion, parameter-only checkpoint generation, and model documentation ([convert checkpoint](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/convert_checkpoint.html), [models](https://maxtext.readthedocs.io/en/latest/reference/models.html), [glm5](https://maxtext.readthedocs.io/en/latest/reference/models/glm5.html)).
- **Gemma 4 26B MoE Optimizations**: Optimized Gemma 4 26B MoE training on TPU by sharding `Gemma4MoE.pre_forward_scale_2` on the `norm` axis to eliminate per-layer 1D all-reduces, implementing direct split-half RoPE in embeddings, adding a custom VJP for `_split_gate_up` to concatenate gate and up half-gradients in a single step, and introducing `moe_unsliced_prefused_wi` to pass fused `wi` across `shard_map` as a single operand and eliminate an all-gather per layer.
- **Hy4 Explicit Sharding & FSDP Weight Prefetch**: Enabled explicit sharding (`shard_mode=explicit`) and FSDP weight prefetch with deferred backward reduce-scatter for the Hy4 decoder, resolving sharding mismatches across Hy4 layers and dot-product attention with learnable attention sinks.
- **DeepSeek Engram Tokenizer Memoization**: Memoized the engram tokenizer and `NgramHashMapping` across engram layers in DeepSeek models (`src/maxtext/models/deepseek.py`), eliminating repeated tokenizer decoding passes during model initialization.
- **Wan 2.2 TI2V 5B Architecture**: Brought up the Wan 2.2 TI2V 5B text-to-video model in MaxText-M3, adding the Wan 2.2 residual VAE with 48 latent channels and 2x2 patchification, mapping parameters in `WAN2_1_HF_TO_MAXTEXT`, and registering conversion and sampling pipelines.
- **Kimi-K3 Architecture & Onboarding**: Added the Kimi-K3 model architecture featuring KDA/MLA hybrid attention, latent MoE feed-forward layers, Attention Residuals (AttnRes), SiTU activations, scanned layer execution (`scan_layers`), and HuggingFace checkpoint parameter and shape mappings.
- **M3 Parameter Sharding & Conformance Suite**: Sharded M3 model parameters directly from their logical axes, and expanded the M3 conformance suite with Checks 9a–9c (bfloat16 forward parity, packing and padding isolation, expert parallel parity) and Checks 10–12 (optimizer update and frozen weight decay, sharded checkpoint slice loading, full-scale topology ahead-of-time and remat HBM verification).

##### Pre-Training

- **M3 Diffusion Training Loop for Wan 2.x**: Added the M3 diffusion training loop (`src/maxtext/m3/train/loop_diffusers.py`) with flow-matching loss, AdamW optimization, per-layer `nnx.remat`, synthetic and TFRecord latent inputs, and the `wan2.1-t2v-1.3b.yml` configuration.
- **GatedDeltaNet Chunk Rule Optimization**: Optimized the GatedDeltaNet (GDN) chunk rule with block-doubling VJP and head-repeat elimination.
- **Cross-Entropy `bfloat16` Logits Residual & Stochastic Rounding**: Added `ce_bf16_logits_residual` (and `residual_dtype` on `cross_entropy_with_logits`) to save model-dtype logits for the cross-entropy backward pass, and added `param_update_stochastic_rounding` to preserve small optimizer updates on `bfloat16` weights without an fp32 master copy.
- **Tokamax GatedDeltaNet Adapter & Optimizations**: Added the Tokamax GatedDeltaNet adapter (`use_tokamax_gdn`) for `qwen3_next` and `qwen3_5` to dispatch chunked GDN recurrence onto Mosaic TPU kernels across auto and explicit sharding, and unlocked configurable chunk sizes up to 128, two-pass bfloat16 computation (`gdn_two_pass_bf16`), multi-document sequence packing, and sequence-mode context parallelism (`cp_size > 2`).
- **DeepSeek-V4 Two-Pass CSA Indexer Teacher**: Added an opt-in two-pass unchunked teacher (`csa_teacher_two_pass`) in `calculate_csa_indexer_loss` that computes logsumexp and recomputes softmax exponentiation from bfloat16 scores across passes with an intermediate optimization barrier, avoiding large 4-D float32 probability allocations and loop-invariant mask broadcasts during scanned layer execution.
- **Bidirectional Full Attention on TPU Ulysses Context Parallelism**: Enabled non-causal bidirectional full attention (`attention_type="full"`) on TPU Ulysses context parallelism meshes, constructed Tokamax `FullMask` on the Ulysses Splash attention path for bidirectional and packed-segment sequences, protected causal pre-training objectives from label leakage, and updated non-causal FLOPs accounting ([sharding](https://maxtext.readthedocs.io/en/latest/guides/optimization/sharding.html)).
- **Shared M3 Splash Attention Kernels**: Added shared `AttentionKernel` and `SplashConfig` descriptors in `src/maxtext/m3/core/kernels.py` supporting `splash`, `tokamax`, and `xla` backends with static sharding descriptors, TPU v7x `SEQ_MINOR` and `HEAD_DIM_MINOR` layouts, sliding-window `LocalMask`, GQA 2x query-head stacking (`sa_gqa_head_stacking`), and packed-sequence segment masking.
- **Context Parallelism & Ulysses Attention Optimizations**: Added attention-local context-parallel load balancing with hoisted load-balancing IDs and no-self-copy ordering, and enhanced Ulysses attention with GQA/MQA KV head replication for small head counts, packed QKV all-to-all communication, layout pinning, and `ulysses_qkv` remat ([sharding](https://maxtext.readthedocs.io/en/latest/guides/optimization/sharding.html)).
- **Sparse-Indexer Context-Parallel Memory Optimization**: Implemented a memory-efficient backward pass for the sparse-indexer context-parallel attention path, resolving out-of-memory compilation bottlenecks at 128K context lengths on multi-chip slices.
- **GatedDeltaNet Pre-Training Optimizations**: Added Pure-JAX sequence packing, segmented Conv1D, and block-doubling chunk inversion; deferred GQA `jnp.repeat` inside chunk and autoregressive gated delta rules to execute matmuls at key head dimensions; and added projection/norm layouts, optional `embed_gdn` logical axis support, and FP8 projection kernels for GDN layers.
- **DeepSeek-V4 Rotary Embedding Numerical Parity**: Computed DeepSeek-V4 RoPE `inv_freq` on the host CPU in float64 math to prevent XLA power approximation drift on TPU and match PyTorch reference values bit-exactly.
- **Vocabulary Tiling Loss Optimization**: Merged forward and backward scans in NNX vocabulary tiling loss to reduce scan overhead and optimize memory bandwidth during tiled cross-entropy computation.
- **Compressed Self-Attention Mask Construction**: Added `use_csa_vmap_selection_mask` to support constructing the Compressed Self-Attention (CSA) top-k selection mask via a vmapped scatter of selected block IDs as an alternative to broadcast-compare operations.
- **JAX Pre-Training Upgrade**: Upgraded JAX to 0.12.0.1 for pre-training environments.

##### Post-Training

- **Ming Thinker Audio SFT**: Added speech + text to text supervised fine-tuning (SFT) for the Ming thinker (`sft-audio-gigaspeech.yml`), including a Grain Parquet audio preprocessing branch (`train_audio_column`, `eval_audio_column`, `audio_max_mel_frames`), dummy audio batch sizing, and `nnx_aux`/`model` checkpoint restoration.
- **Weight Sync & Weight Planner Enhancements**: Added a sampler weight spec check before Raiden bind, JIT-cached non-identity target-free conversion groups in `MaxTextToMaxTextConverter.convert_streaming`, and replaced per-step `gc.collect()` calls during Raiden buffer purging with explicit `.delete()` of unaliased staged `jax.Array` buffers.
- **vLLM Scanned Checkpoint Layout Auto-Detection**: Added automatic scanned checkpoint layout detection to `scanned_checkpoint_loader` along with fixes for padded MoE restoration and unsharded pre-fused `wi` splitting.
- **Weight Planner Infrastructure & Layout Metadata**: Introduced weight layout metadata structures and leaf name flattening in `maxtext.weights.layout` as part of the consolidated weight conversion package, and added the `use_weight_planner` and `weight_sync_manifest_check` configuration flags with validation across training and RL configs.
- **Tunix Post-Training Dependency Update**: Updated the `google-tunix` post-training dependency pin to commit `21fa70f92a` (version 0.1.9) in `post_train_github_deps.txt`, relaxing JAX version bounds and enabling `grpo_loss_fn` to read the sampler.
- **Tunix Post-Training Sharding & CP Validation**: Explicitly rejected load-balanced context parallelism in non-SFT post-training workflows (`train_dpo`, `train_rl`, `train_distill`, and `save_top_k_teacher_logits`) to prevent token misalignment, and passed 2D mesh weight sharding directly to Tunix.
- **vLLM Rollout & Hybrid Cache Integration**: Added `scanned_checkpoint_loader` (`ScannedCheckpointTarget` and `load_and_convert_scanned_checkpoint`) for in-process vLLM rollout weights, installed dual-pool `TPUHybridKVCacheCoordinator` hooks during `patched_get_kv_cache_spec` for hybrid Qwen3-Next and Qwen3.5 rollouts, and added generic vLLM >= 0.33 hybrid Mamba configuration hooks and `MambaMetadata` state index mapping.
- **Gemma 4 GRPO RL Recipe**: Added an end-to-end GRPO RL training recipe and tutorial for Gemma4-e2b on TPU v7x using OpenMathInstruct-2 with 8k response lengths ([post training index](https://maxtext.readthedocs.io/en/latest/tutorials/post_training_index.html), [rl gemma4 e2b](https://maxtext.readthedocs.io/en/latest/tutorials/posttraining/rl_gemma4_e2b.html)).
- **SFT Context Parallelism Load Balancing**: Added batch reordering hooks to `SFTDataHooks` when `context_parallel_load_balance=True`, permuting train and evaluation batches to align token order with load-balanced causal attention masks, and reordered completion masks for block-diffusion SFT.
- **Tunix RL Integration & Diagnostics**: Updated the `google-tunix` dependency pin to support the callback-based `with_fwd_only_fn` trainer API, aligned GRPO engine compilation and loss tests, and labeled MaxText RL Managed ML Diagnostics runs with `rl_orchestrator=tunix`.

##### Multimodal

- **Model-Agnostic Synthetic Multimodal Dataset**: Added `SyntheticMultimodalDataSource` in `src/maxtext/data/synthetic_multimodal.py` for dataset-level synthetic multimodal benchmark and testing workloads, supporting RGB image generation with configurable resolutions and counts per example via `synthetic_modalities`.
- **Ming Audio Processing & Conversion**: Added audio conversion utilities, processor implementations, audio decoding pipelines, and configuration support for Ming talker models (`ming-3.0-audio-tiny-talker.yml`).

##### Performance

- **Shared M3 MoE Executor & Dropless EP Overflow Buffer**: Added the shared `MoEExecutor` (`src/maxtext/m3/core/moe.py`) supporting `dense`, `ragged_dot`, `gmm_v2`, and `tokamax` backends with EP/TP `ragged_all_to_all` dispatch/combine and zero expert-weight all-gather, adopted it for Qwen3.8, GraniteMoE, and multi-rank EP GLM-5.3, and added a capacity-bounded multi-round dropless MoE EP overflow buffer (`moe_dropless_buffer_factor`).
- **SparseCore MoE Gather-Reduce, Custom Remat, & Scale Folding**: Added `moe_sc_gather_reduce` (default off) to gather tokens directly into expert order and run top-k sums (`num_experts_per_tok` in 1, 2, 4, or 8) on the TPU v7x SparseCore gather-reduce kernel, added the `moe_routed_output` custom-remat tensor in `RoutedMoE` for `remat_policy=custom`, and added `moe_fold_expert_scale_into_wo` (default off) for Gemma 4 `sparse_matmul` training to fold `per_expert_scale` into sharded `wo` once instead of per token.
- **MoE FP8 Replication & Unpermute Alignment**: Wired dynamic and static FP8 replication into `RoutedMoE`, and enabled transposed MoE combine in `RoutedMoE.unpermute` whenever `num_experts_per_tok % 8 != 0` to keep `tokens` sublane-aligned on pure-FSDP runs.
- **Sharded Muon Optimizer Enhancements**: Added the opt-in `muon_per_head_qkv` flag for independent per-head Muon orthogonalization on attention QKV projections, selected the minimal subset of matrix mesh axes for Muon batch all-to-all (`_select_minimal_matrix_axes`), and grouped compatible padded 3D Muon leaves across the parameter tree before batch all-to-all (`pack_compatible_tensors`).
- **Rematerialization & FSDP Prefetch Intermediate Propagation**: Added M3 rematerialization, hybrid loop barriers, and activation savepoints; added `scan_remat_prevent_cse` to set `prevent_cse=True` on scanned decoder layer `jax.checkpoint` regions; and propagated sown `nnx.Intermediate` state through `fsdp_prefetch` when `propagate_intermediates=True` ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)).
- **GPU Collective Overlap Priority Scheduling**: Added priority scheduling to `gpu_collective_overlap_pass.py` so high-priority ops are preserved during latency-hiding scheduling, and updated instruction matching for XLA module fingerprint prefixes.
- **Single-Trace AOT Abstract State Initialization**: Added `get_abstract_state_nnx_with_graphdef` so `train_compile.get_shaped_inputs` obtains `abstract_state`, annotations, shardings, and `graphdef` in a single `nnx.eval_shape` trace without redundant model init tracing.
- **Ring-of-Experts Chunk Pipeline Schedules & Row-Major Reduce-Scatter**: Added opt-in Ring-of-Experts chunk scheduling modes (`moe_ring_pipeline_mode="combine_per_chunk"` and `"software_pipeline"`) to overlap SparseCore token all-gathers and combine reduce-scatters with TensorCore expert GEMMs without backward optimization barriers, added forward-only row-major reduce-scatter layout constraints (`ring_of_experts_row_major_reduce_scatter=True`) to avoid layout transpose copies, preserved chunk ordering across remat policies, and guarded pipelining against runtime `moe_chunk_barrier` overrides.
- **MoE Compacted Fallback Capacity & Packed RoE Routing Gather**: Added `moe_fallback_topk_capacity` to compact tokens requiring router fallback under router replay into bounded rows and skip full `top_k` on forced and padding tokens, added `moe_roe_packed_routing_gather` to route local tokens once and all-gather routing state as a single tensor across the EP group under Ring-of-Experts, and aligned `token_mask` partitioning in `RoutedMoE.sparse_matmul`.
- **M3 Sub-8-bit & Microscaling (MX) Quantization**: Added int4, fp4, and OCP Microscaling (MX) quantization recipes (`jax_mxfp8` and `jax_mxfp4`) in `src/maxtext/m3/infra/quantization.py`.
- **Qwix KV-Cache Quantization**: Migrated KV-cache quantization from AQT to Qwix (`quantize_kvcache=True`), storing cached keys and values in `kv_quant_dtype` (`int8`, `int4`, or `fp8` / `float8_e4m3fn`) with bfloat16 scales for decoding while keeping prefill in full precision.
- **MoE Quantization & FP8 Weight Replication**: Added static-scale FP8 quantization to MoE expert-parallel ragged all-to-all communications (`moe_quantize_token_all_to_all_method="static_scale"` and `moe_quantize_combine_bwd_method="static_scale"`) ([quantization](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/quantization.html)), and supported home-quantized FP8 weight replication in `moe_replica_weights` by quantizing weights on home shards before dispatch and skipping scale collectives under fixed calibration.
- **MoE 3D GMM & TGMM Upstream Tokamax Routing**: Routed explicit-tile 3D-involved `gmm_v2` and `tgmm_v2` calls in `src/maxtext/kernels/megablox/ops.py` to upstream Tokamax (`gmm_fuser` and `gmm_v2` / `tgmm_v2`) for aligned dividing 3D shapes without partial sum at 0.96 VMEM budget when `tokamax >= 0.0.18`.
- **Fused TensorCore Pallas MoE Combine & Permute Kernels**: Added experimental fused TensorCore Pallas kernels for MoE token permute and combine (`moe_tc_combine` and `moe_tc_permute`) forward and backward passes during pure-FSDP MoE training ([moe configuration](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html)).
- **M3 Multi-Axis Mesh, Explicit Sharding, and Sequence Parallelism**: Extended `src/maxtext/m3/core/sharding.py` with 8-axis and custom ring mesh construction, explicit sharding (`ShardMode.EXPLICIT`) on Qwen3 models including ZeRO-1 support, and Megatron Sequence Parallelism via `ici_tensor_sequence_parallelism` and `dcn_tensor_sequence_parallelism`.
- **Pure-FSDP MoE Combine Transpose Gating**: Gated `(k, tokens)` routing transpose before combine in `RoutedMoE.unpermute` on `ep_size > 1`, `prefetch_fsdp_weights`, or `moe_use_direct_token_gather`, falling back to direct `(tokens, k)` combine on pure-FSDP runs to avoid redundant transposes and activation gathers.
- **Online Hot-Expert Replication**: Added dynamic online hot-expert replica planning, weight-move operations, configuration flags and validation, and integration into `RoutedMoE` to replicate frequently activated experts across devices at runtime.
- **MoE Padding Exclusion & Routing Remat**: Added `moe_exclude_padding_from_routing` to activate padding token masks and prevent zero-segment padding tokens from consuming routing capacity in packed RL micro-batches ([moe configuration](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html)), and supported preserving top-k and packed routing state across remat boundaries via `moe_packed_routing_maps`.
- **Ring-of-Experts & Ragged Routing Enhancements**: Added count-based routing index math (`moe_routing_index_math="count"`), ragged sort full-buffer index clamping, and masked unsort spread for Ring-of-Experts; enabled multi-chunk token processing (`num_moe_token_chunks > 1`) on the ragged all-to-all expert-parallel path; and extended `log_required_ragged_buffer_factor` logging.
- **MoE Quantization Enhancements**: Added per-leg rowwise FP8 quantization to MoE expert-parallel ragged all-to-all communications ([quantization](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/quantization.html)), and supported dynamic absmax weight scaling for MoE quantized weight all-gather (QWAG) ([moe configuration](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html)).
- **SparseCore & GMM Kernel Optimizations**: Accelerated partly filled tile computation in 128- and 256-row chunks on TPU v7x in `gmm_v2`, capped `ragged_gather_reduce_v2` column chunk sizes on large Ring-of-Experts inputs to fit within SparseCore memory, and re-enabled layout passes in `ragged_gather_reduce_v2` via bitcast conversions.
- **Qwen3-235B TPU v7x Collective & Host Prefetch Overlap**: Overlapped exposed collectives and host prefetch for Qwen3-235B on TPU v7x, including fused QKV and MoE fused GMM3D kernel optimizations.
- **FSDP Prefetch Pipelining & Kernel Reuse**: Pipelined DCN gradient all-reduce one layer behind ICI reduce-scatter in FSDP prefetching across both homogeneous and inhomogeneous pipelines ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)), and added `query_proj_kernel_gather_once` and `gather_scanned_kernels_once` optimizations to reuse gathered FSDP kernels across forward and backward passes.
- **CP-as-EP Dense Mesh Rules & Gradient Reduction**: Added `cp-as-ep-dense-no-cp` and `cp-as-ep-dense-fsdp` custom mesh rules to remap dense weights off context axes onto FSDP and expert axes ([custom mesh and rule](https://maxtext.readthedocs.io/en/latest/guides/optimization/custom_mesh_and_rule.html)), introduced `dense_grad_reduce='all_reduce'` to avoid backward collective-permutes, and added opt-in `moe_wo_fsdp_on_mlp` sharding on `RoutedMoE.wo`.
- **Sharded Muon Reshaping & Newton-Schulz Optimization**: Optimized tensor reshaping and Newton-Schulz execution in the sharded Muon optimizer for improved training efficiency.
- **Large-Scale Startup & Host Loop Efficiency**: Wrapped NNX module construction in `from_pretrained` with logical-to-physical sharding rules, cached synthetic batch generation inside `jax.jit` across iterations, optimized host-offload initialization, evaluated learning rate schedules directly on the host CPU, and batched metric scalar transfers in `MetricLogger` to eliminate host-loop stalls in Pathways and large multi-host runs.
- **Qwen3 TPU7x FP8 Kernel Optimizations**: Added fused FP8 QKV and output projection kernels with integrated QK-RMSNorm and RoPE for Qwen3 attention, fused the Qwen3 MoE expert execution path into Lineage GMMv2 kernels with in-kernel gather and TensorCore combine, wired deferred norm-gradient reductions into Qwen3 and `NNXDecoder`, and introduced configuration knobs and FP8 helper utilities for the Qwen3-235B v7x training stack.
- **Dynamic MoE Token Quantization**: Added per-token (channelwise) dynamic absmax calibration to `moe_quantize_token_all_gather` under ring-of-experts, enabling token all-gather quantization to be used with full FP8 absmax recipes ([moe configuration](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html), [quantization](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/quantization.html)).
- **FSDP Prefetch Overlap & Qwix Quantization**: Added a dedicated post-scheduler overlap transform for FSDP prefetch (`fsdp_prefetch_overlap_transform.py`) ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)), preserved Qwix quantization state across `custom_vjp` FSDP prefetch backward passes by caching forward residual layouts, and upgraded `qwix` to 0.1.9 and 0.1.10.

##### Checkpointing / Goodput

- **Dynamic SafeTensors Peak HBM Reduction**: Stacked composite leaves one by one and joined reshard slices in pairs during `safetensors_dynamic` in-memory transforms to lower peak HBM usage on large scanned MoE models.
- **Orbax `MultiprocessingOptions` in `MaxTextTrainingEngine`**: Accepted Orbax `MultiprocessingOptions` in `MaxTextTrainingEngine` checkpointing to support saving and restoring checkpoints from a subset of JAX processes (such as trainer ranks sharing a distributed world with rollout ranks).
- **Colocated Python Checkpointing for Pathways**: Enabled `colocated_python_checkpointing` in the training engine's `CheckpointManager` on Pathways, allowing worker host sidecars to read and write OCDBT and Zarr3 checkpoints directly with worker memory budgets (`checkpoint_storage_device_host_concurrent_gb`) and preserving host-offloaded optimizer leaves on restore.
- **Elastic Training Retry Policy Migration**: Migrated the Pathways elastic training runner to pass `retry_policy=manager.ElasticRetryLimit(config.elastic_max_retries)` when invoking `Manager.elastic_retry`, replacing the deprecated `max_retries` argument while preserving existing retry behavior.
- **Dynamic SafeTensors Streaming & Checkpoint Loading**: Added multi-layer streaming and grouped small-tensor host reads for `safetensors_dynamic` loading, supported DeepSeek-V4 checkpoint structures, added padded row reads with `F8_E8M0` scale parsing and quantization configurations in `SafetensorsReader`, gated dynamic streaming behind an opt-in flag while defaulting to the Orbax loader, and added documentation guides ([checkpointing solutions](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions.html), [safetensors dynamic](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/safetensors_dynamic.html)).
- **Elastic Training Batch Modes & Resilience**: Added the `constant_grad_accum` elastic mode, bounded per-device batch sizes in `constant_padded` mode to fall back to growing gradient accumulation when exceeding HBM budgets, prevented padding rows from skewing MoE routing capacity, auxiliary loss, and routed-bias updates, and added single-host and multislice convergence verification for `constant_padded` resizes ([run maxtext elastic training](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_elastic_training.html)).
- **Default Goodput Recording & Monitoring**: Enabled Goodput recording and monitoring by default in base configurations while disabling inside test runners, and added CI regression tests to protect against step-time overhead.
- **Multi-Tier Checkpointing Backup Optimization**: Removed redundant pre-save existence checks from `save_checkpoint(backup=True)` to rely on Orbax's native duplicate step handling ([multi tier checkpointing](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/multi_tier_checkpointing.html)).
- **In-Memory Snapshotting GKE Runbook**: Added a comprehensive GKE runbook and operational guide for MaxText in-memory snapshotting with Pathways across Grain ArrayRecord workloads, covering Cluster Toolkit and JobSet configurations, pause/resume, and replica resizes ([run maxtext](https://maxtext.readthedocs.io/en/latest/run_maxtext.html), [run maxtext elastic training](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_elastic_training.html), [run maxtext snapshotting](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_snapshotting.html)).
- **Multi-Tier Checkpointing Targeted Backups**: Added `backup=True` support to `save_checkpoint`, enabling training loops to trigger persistent backups on specific epoch or phase boundaries independently of periodic backup intervals ([multi tier checkpointing](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/multi_tier_checkpointing.html)).
- **High-Performance Sharded Safetensors Reader**: Implemented `SafetensorsReader` to stream HuggingFace checkpoint tensors directly into sharded `jax.Array`s via parallel ranged reads and immediate host-to-device transfers.

##### Usability

- **Automatic XProf Pipeline Stage Profiling**: Added automatic in-place XProf pipeline stage profiling and an extensible trace lens whenever SPMD pipeline parallelism (`PP > 1`) runs with `profiler=xplane` ([xprof user guide](https://maxtext.readthedocs.io/en/latest/guides/monitoring_and_debugging/xprof_user_guide.html), [optimization](https://maxtext.readthedocs.io/en/latest/guides/optimization.html), [pipeline parallelism profiling](https://maxtext.readthedocs.io/en/latest/guides/optimization/pipeline_parallelism_profiling.html)).
- **M3 Performance & Memory Parity Harness**: Added `src/maxtext/m3/train/perf_parity.py` to benchmark M3 performance and memory parity against legacy MaxText.
- **Dependency Floor Updates**: Raised version floors to `grain>=0.2.19` and `tokamax>=0.0.18` (for TPU), and required `tpu-info>=0.14.2` in TPU post-training dependencies to avoid `tpu_info.cli` import conflicts.
- **CPU Checkpoint Conversion Scripts & Tutorials**: Moved end-to-end checkpoint conversion scripts from TPU test suites to CPU (`tests/end_to_end/cpu`), enabling shared execution across TPU and GPU workflows, and updated post-training tutorials ([convert checkpoint](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/convert_checkpoint.html), [rl gemma4 26b](https://maxtext.readthedocs.io/en/latest/tutorials/posttraining/rl_gemma4_26b.html), [rl qwen3 30b](https://maxtext.readthedocs.io/en/latest/tutorials/posttraining/rl_qwen3_30b.html)).
- **Grain Memory-Mapped Dataset Mixture Resource Budgeting**: Partitioned `grain_num_threads` and `grain_prefetch_buffer_size` across memory-mapped (`mmap`) dataset mixture components in `get_mmap_dataset` proportional to normalized component weights, preventing host memory exhaustion and thread oversubscription.
- **Cached Dependencies Container Image Builds**: Documented building and using cached dependencies-only container images for faster local and reproducible MaxText container builds ([build maxtext](https://maxtext.readthedocs.io/en/latest/tutorials/build_maxtext.html)).
- **ml-dtypes Floor & Nightly JAX Dependency Resolution**: Raised the `ml-dtypes` version floor to `>=0.7.0` across requirements files, and updated nightly setup scripts to query the JAX nightly index with safe dependency resolution.
- **Sensitive Configuration Key Redaction**: Excluded secret configuration keys from being serialized to TensorBoard logs and `config.yml` artifacts in Google Cloud Storage.
- **Benchmark Recipe Configuration Overrides**: Exposed configuration overrides for elastic training, Goodput, checkpointing, and data inputs across benchmark recipes and the Cluster Toolkit (CTK) runner.
- **Grain Dataset Mixture Resource Budgeting**: Partitioned `grain_num_threads` and `grain_prefetch_buffer_size` across ArrayRecord mixture components in `IterDataset.mix` proportional to normalized weights to prevent host memory exhaustion, and permitted zero thread and buffer values when prefetching is disabled.

#### Bug Fixes

- Fixed packed sequence masking (`NO_MASK`, `PADDING`, `CAUSAL`, `PADDING_CAUSAL`) and pre-Hopper fallback to dot-product attention in cuDNN JAX attention (`cudnn_flash_jax`), and lifted the `AttentionType.FULL` guard.
- Fixed NaN losses in block-masked flash attention for query rows with no key in an active tile under sparse-indexer context-parallel attention.
- Fixed unbatched evaluation iterators when `grain_use_elastic_iterator=True` by scoping elastic iterator handling to training and fixing post-resize integer local batch sizing with `eval_per_device_batch_size`.
- Fixed silent 2D weight gradient corruption on pinned SparseCore FSDP reduce-scatter by reshaping tensors whose per-core scattered dimension is not divisible by 8.
- Fixed `from_pretrained` warm-start failures (`load_parameters_path`) from OCDBT or Zarr3 checkpoints when `ENABLE_PATHWAYS_PERSISTENCE=1` forces Zarr v2 for training saves, by detecting the on-disk checkpoint format and using a checkpointer-scoped handler without mutating the global Pathways registry.
- Fixed DeepSeek-V4 rematerialization initialization with Qwix FP8 using `disable_quant_stats_update`.
- Stabilized DeepSeek-V4 train state routing bias dtypes to prevent step-1 recompilation and retained unused train-state inputs so overwritten Qwix FP8 statistics remain eligible for buffer donation.
- Disabled Qwix interception inside upstream Tokamax `gmm_v2`/`tgmm_v2` and JIT fuser routes via `@quantizations.without_qwix_interception`.
- Fixed missing beginning-of-sequence (`<bos>`) tokens in text decode prompts for models whose tokenizer includes a chat template when `use_chat_template=False`.
- Pointed the emergency checkpoint manager's replica axis index at the `data` mesh axis so emergency checkpointing triggers as expected when `diloco` is active.
- Fixed single-controller Pathways host memory exhaustion during warm-start checkpoint loads via `load_parameters_path` in `from_pretrained` by registering checkpointer-scoped Pathways array handlers for Zarr v2 checkpoints.
- Fixed pre-fused MoE weight updates under the Muon optimizer by splitting `[wi_0 | wi_1]` along the output dimension during Newton-Schulz iterations, supported `moe_unsliced_prefused_wi` with online expert replication, and honored `force_dropless` in combine stages.
- Fixed uninitialized receive buffer tail rows during dropless expert-parallel dispatch under quantization when `use_ragged_sort=False` in `RoutedMoE`.
- Resolved tokenizer paths at load time in the active data-loading process rather than baking controller paths during configuration parsing, ensuring correct path resolution in colocated Pathways sidecar environments.
- Fixed sharding and post-scheduler overlap issues when FSDP weight prefetching is combined with context parallelism across all-gather and ring strategies ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)).
- Flushed the background worker thread in `GoodputRecorder` after recording `job_end_time` so all Cloud Logging entries are committed before process exit.
- Fixed `vllm_decode` failures for GPT-OSS on the fused MoE path of `MaxTextForCausalLM` by ensuring compatibility with tpu-inference's GMM_v2 kernel.
- Fixed external KV cache allocation in `MaxTextForCausalLM` with `scan_layers=True` so each scanned GPT-OSS layer receives its own vLLM KV cache.
- Fixed weight unrolling in direct MaxText-to-vLLM rollout synchronization with `scan_layers=True` by determining layer structure from the weight tree rather than the model name.
- Fixed missing beginning-of-sequence (`<bos>`) token formatting in Gemma 3 multimodal prompt processing.
- Fixed TPU v7x SparseCore 3D reduce-scatter, SC0/SC1 queue parsing, and VMEM DMA buffer handling in FSDP prefetching.
- Fixed 64-bit modular hash integer overflow in Engram `NgramHashMapping` when running with `jax_enable_x64=False`.
- Fixed uninitialized dispatch buffers and local permutation tail sentinel values in `moe_ragged_all_to_all` when token dropping is enabled via `ragged_buffer_factor > 0`.
- Fixed boolean optimizer state restoration under Pathways persistence with `skip_step_on_spikes` enabled by requiring `orbax-checkpoint>=0.12.11`.
- Fixed `group_offset` handling in ring-of-experts MoE when routing expert tokens across device mesh ranks.
- Cast `RoutedMoE` combine einsum output back to the module dtype when `capacity_factor > 0` and float32 gate logits are used, preventing scanned decoder layer carry dtype check failures under bfloat16.
- Raised an explicit `ValueError` when JAX device discovery fails during configuration validation instead of silently falling back to a single device and causing downstream indivisibility errors during `pjit` execution.
- Fixed NNX checkpoint restoration in `generate_param_only_checkpoint` and `standalone_checkpointer` by setting the PRNG implementation to `unsafe_rbg` to align key shapes with training checkpoints.
- Fixed multi-host HuggingFace checkpoint conversion in Qwen3.5 parameter hooks by operating on `jax.numpy` arrays when sharded inputs are present instead of falling back to host NumPy.
- Added validation for ramp-up batch size settings in the Pydantic configuration schema to reject non-positive increments and invalid step ranges early.

#### Deprecations

- Deprecated the forked `gmm_v2` and `tgmm_v2` Pallas Mosaic TPU kernels (`pallas_mosaic_tpu_v2_gmm_kernel.py` and `pallas_mosaic_tpu_v2_tgmm_kernel.py`) in favor of upstream Tokamax.
- Removed complex floating-point dtype support from the sharded Muon optimizer in favor of standard real dtypes.
- Migrated all uses of `pltpu.emit_pipeline*` to explicit indices in Pallas Mosaic TPU kernels ahead of deprecating implicit program grid indexing.

### v0.2.6

#### Changes

##### Models

- **GraniteMoE Architecture & M3 Onboarding**: Added GraniteMoE (`granite-3.0-1b-a400m`) support in M3, including pure Flax NNX decoder layers, checkpoint parameter mappings, conformance and real-weight TPU parity tests, and the `model-bringup-m3` agent skill.
- **M3 Model Conformance & Spec Discovery**: Added CPU conformance specifications for Qwen3-0.6B and GLM-5.3-Flash, wired lazy dynamic spec discovery via `pkgutil.iter_modules` into `conformance_test`, and hardened pure-array NNX transform boundaries and scanned expert all-gather detection.
- **MoE Router Precision & Qwen3 Shared Experts**: Preserved float32 precision for router inputs in `RoutedMoE` to prevent premature downcasting and wired `float32_gate_logits` to the Qwen3 shared expert gating path for numerical stability.
- **GLM-5.3-Flash Architecture & Training Integration**: Consolidated the GLM-5.3-Flash model architecture submodules into a single `modeling_glm5_3_flash.py` module and relocated configurations to `src/maxtext/m3/configs/glm5_3_flash_config.py` per M3 single-file-per-model conventions; implemented the Layer-45 NextN Multi-Token Prediction (`G8-mtp`) block and training integration; added dense-mask DSA attention dispatch (`dsa_attention_implementation="dense_mask"`); established explicit `return_aux` contracts and heterogeneous super-block slot alignment; and implemented training loss modules with float32 masked cross-entropy, load-balancing loss, and AdamW optimizer parameter freezing in `glm5_train.py` alongside lazy FLOPs calculations.
- **GLM-5.3-Flash Checkpoint Conversion & Parity Verification**: Added single-owner checkpoint conversion specifications (`iter_conversion_specs`) with mixed-dtype float32 router parameters and host NumPy FP8 block-128 dequantization in `glm5_ckpt.py`; exported unit test suites to GitHub; and added end-to-end gradient and logits parity test suites across all three decoder block architectures (`l0_kda_dense`, `l3_mla_moe`, `l4_kda_moe`) and real model slices against HuggingFace references.
- **Qwen3.8-Flash-Next Architecture & Tooling**: Assembled the complete end-to-end Qwen3.8-Flash-Next model architecture with 4-stream Hyper-Connection residuals, heterogeneous 4-layer cycle blocks (3 GDN linear attention + 1 QSA sparse attention), Layer-2 Pre-Layer Embedding (PLE), and 512-expert Sparse MoE feed-forward blocks supporting both unrolled and scanned execution; added TPU kernel paths for GDN, QSA, and MoE; enabled FSDP batch sharding, scan remat, and per-chip MoE dispatch; implemented the Multi-Token Prediction (MTP) draft layer and integrated loss; and added training TFLOPs calculations and checkpoint conversion support.
- **Hy4-Preview Architecture & FLOPs Accounting**: Onboarded the Hy4-preview model architecture (`hy4-preview.yml`), combining Gated MLA, DeepSeek Sparse Attention (DSA) indexers, Identity Hyper-Connections (iHC), and routed MoE feed-forward blocks with HuggingFace checkpoint conversion and parameter mappings; added training TFLOPs calculations modeling Gated MLA projections, top-k sparse attention, and iHC stream expansion; and expanded FSDP weight prefetch guides ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)).
- **GLM-5.3-Flash Architecture & Onboarding**: Added full M3 modeling support for GLM-5.3-Flash (`glm5.3-flash`), including configuration and sharding foundations, Kimi Delta Attention (`Glm5KdaAttention`) and primitive modules (`l2norm`, `Glm5RMSNormGated`, `Glm5ShortConv1d`), full-attention sub-blocks (`Glm5DsaMlaAttention`) with k-pooled lightning indexing (`Glm5Indexer`), feed-forward and routed Mixture-of-Experts (MoE) stacks (`glm5_moe.py`), Manifold-Constrained Hyper-Connections (mHC), heterogeneous Transformer decoder blocks, 4-layer super-block scanning and rematerialization (`glm5_scan.py`), checkpoint conversion (`glm5_ckpt.py`), mini-slice creation utilities, and lazy factory model registration.
- **Qwen3.8-Flash-Next Architecture**: Added M3 modeling implementation and YAML configurations for Qwen3.8-Flash-Next (`qwen3.8-flash-next.yml`, `qwen3.8-flash-next-mini.yml`), including 4-stream Gated Residual (Hyper-Connection) NNX modules, Gated DeltaNet (GDN) linear attention with float32 chunked scan, Qwen Sparse Attention (QSA), Indexer with partial interleaved mRoPE, Sparse MoE blocks with 512 routed and 1 gated shared expert, and SplitMix64 n-gram hashing with Layer-2 Parameterized Linear Embedding (PLE) modules.
- **Ming Architecture**: Added Ming hybrid KDA/MLA text decoder with scanned execution, inhomogeneous layer cycling alternating between gated Multi-Head Latent Attention (MLA) and Kimi Delta Attention (KDA), DeepSeek-style routed MoE, and the `ming-3.0-audio-tiny.yml` model configuration.
- **DeepSeek-V4-Pro (1600B) Support**: Added DeepSeek-V4-Pro (1.6T parameters, 384 routed experts) model configuration (`deepseek4-1600b.yml`), HuggingFace parameter and shape mappings, checkpoint conversion, and end-to-end test pipelines ([supported models and architectures](https://maxtext.readthedocs.io/en/latest/reference/models/supported_models_and_architectures.html)).
- **DeepSeek-V4 Sequence-Wise Router Balance Loss**: Enabled the sequence-wise auxiliary load balancing loss for DeepSeek-V4 Sqrt(Softplus) routers (`moe_use_megatron_seq_aux_loss: true`), matching DeepSeek-V3 sequence-wise routing formulations and summing per-layer losses across decoder MoE layers.
- **Qwen3.8 Architecture & Parameter Mappings**: Added model configuration and HuggingFace parameter mapping for Qwen3.8-2.4T-A95B, parameterizing `hf_prefix` in Qwen3.5 mapping and shape builders to support Qwen3.8 variants.
- **M3 Default Sharding**: Added `DefaultSharding` for m3 (Modern MaxText Models) and aligned mesh axis names with legacy MaxText conventions.
- **DeepSeek-V4 Layer Rematerialization**: Honored `remat_policy` in DeepSeek-V4 train-mode layers by running unscanned prefix layers under `jax.checkpoint` within a length-1 scan barrier and applying layer-level rematerialization inside `DeepSeek4ScannableBlock`, avoiding block-level rematerialization to fit large configurations into device HBM.
- **Lineage DeepSeek-V3 Modules & Mesh Sharding**: Synced Lineage DeepSeek-V3 modules into `maxtext/experimental/lineage`, including the branched Splash Attention kernel and 1D expert-parallel sharding; looked up Lineage DeepSeek-V3 weight shardings dynamically by mesh topology; aligned the package with the code that produced the DeepSeek-V3 671B MLPerf Training v6.1 8k-chip result so it runs on released `jax 0.11.1` / `libtpu 0.0.48`; and fed the decoder's final-norm output into the Lineage MTP block, mirroring `mtp_norm_main_hidden_state` (always on for the Lineage path).
- **DeepSeek-V3 Lineage Architecture**: Added Lineage DeepSeek-V3 modules under `maxtext/experimental/lineage` with the exported `deepseek3-671b-lineage` configuration and `embed_router` rule. Lineage is a very efficient implementation of DeepSeek-V3 targeting `pdb=1` using a batch split strategy where the EP comms are fully overlapped (overlapped with splash). Also imported Lineage modules lazily in `lineage_adapter` when `use_lineage=False`, added optional model hooks for alternative DeepSeek-V3 implementations, and added `lineage_expert_permutation` for per-step expert load balancing in the Lineage MoE path.
- **DeepSeek-V4 Multi-Token Prediction**: Added Multi-Token Prediction (MTP) support for DeepSeek-V4 decoder layers along with HuggingFace parameter mapping and shape alignment utilities.
- **WeaverOmni Architecture**: Added the full 36-layer `WeaverOmniTransformer` backbone architecture and tests, supporting the `weaver` and `weaver-mini-diffuser` model configurations.
- **Qwen3.5-9B Model Support**: Added base model onboarding for Qwen3.5-9B, including model configurations, HuggingFace checkpoint conversion, decode workflows, and logit verification.
- **Flax NNX Migration**: Ported the remaining Linen sharding helpers into native MaxText implementations (`sharding.logical_to_spec` and `sharding.with_logical_constraint`), replacing Flax Linen dependencies across KV cache, attention ops, and decoder architectures. Additionally, converted FP8 ops (`Fp8DirectDotGeneralOp`, `NANOOFp8DotGeneralOp`, `Fp8Einsum`, `QwixDotGeneral`, `QwixEinsum`) and HuggingFace checkpoint parameter conversion (`to_maxtext.py`) to native Flax NNX modules, and deleted legacy `ToLinen` layer wrappers and factories.

##### Pre-Training

- **Halo Sliding-Window Context Parallelism & Per-Layer CP**: Added Halo Sliding-Window Context Parallelism (`AttentionOp.tpu_halo_flash_attention`, `local_context_parallel_strategy="halo"`) and per-layer CP strategy resolution across hybrid sliding-window models (`Gemma 2/3/4`, `GPT-OSS`, `OLMo 3`), sequence-sharding Q, K, and V across the context axis and exchanging only the block-aligned W-token K/V halo tail via `lax.ppermute` across contiguous and load-balanced `dual_chunk_swap` layouts.
- **GPU Tokamax Attention Enhancements**: Supported non-causal attention, sliding window masks, and attention logit soft-capping in the GPU Tokamax ragged attention path (`AttentionOp`).
- **Threaded DiLoCo Data-Parallel Submesh Replicas**: Added train loop and input pipeline hooks for training data-parallel replicas on submeshes in threaded Streaming DiLoCo, including `setup_train_loop(..., mesh=None)`, centralized shard index calculations (`input_pipeline_utils.get_dataloading_shard`), and per-process replica configuration fields.
- **JAX Ring Attention**: Implemented JAX Ring Attention across devices using SPMD `ppermute` communication, leveraging JAX Flash Attention forward and backward passes for distributed Context Parallelism.
- **Threaded Streaming DiLoCo Transfer & Optimization**: Added `FragmentTransfer` and Nesterov outer-step utilities for threaded streaming DiLoCo distributed training, supporting shard-local 1-D parameter fragment extraction, asynchronous mesh transfer, and in-place layer parameter application without cross-device resharding overhead.
- **Splash Attention Ops**: Promoted Splash Attention kernels out of experimental ops into standard MaxText attention operations.
- **M3 Profiling Training Loop & Trace Scopes**: Added a lightweight M3 training loop for workload profiling (`maxtext/m3/train/loop.py`) featuring JIT-compiled synthetic batch generation, eliminated per-step NNX graph traversal overhead by caching model and optimizer state with `nnx.cached_partial`, and restored hierarchical `jax.named_scope` tracking for NNX modules in XProf traces.
- **Splash Attention FP8 Scaling**: Added the experimental `sa_q_prescaled_log2e` (folds `log2(e)` into the float32 Q softmax scale before the FP8 cast, so Q is rounded to FP8 once and in-kernel Q scaling is skipped) and `sa_dkv_reuse_scaled_q` (the fused dKV kernel reuses the `log2(e)`-scaled Q for dK) Splash Attention options, both off by default.
- **Splash Attention Stream Chunking Optimization**: Added `sa_ignore_segment_ids` to skip uniform segment mask loading and comparisons in Splash Attention when running continuous stream-chunked `c4_mlperf` datasets, eliminating redundant VPU overhead while preserving position IDs and loss masking.
- **YaRN Cis Optimization**: Built YaRN rotary position embedding `freqs_cis` values directly from `complex(cos(theta), sin(theta))` instead of `jnp.exp(1j * theta)`, avoiding XLA complex exponential expansion and redundant exponential evaluations under explicit sharding.
- **Multi-Token Prediction Hidden State Normalization**: Added `mtp_norm_main_hidden_state` configuration flag to apply decoder normalization before the output head and feed the normalized hidden state directly into the Multi-Token Prediction (MTP) block, aligning with Megatron-LM DeepSeek-V3 behavior.
- **JAX Flash & Splash Attention**: Added the JAX Flash and Splash Attention backward pass supporting Multi-Head Attention (MHA), Grouped-Query Attention (GQA), and Multi-Query Attention (MQA) with block sparsity, causal masking, soft capping, and packed-sequence segment IDs, and exposed `sa_qk_diag_skip`, `sa_sv_diag_skip`, and `sa_qk_diag_grid` configuration flags in Tokamax Splash Attention.
- **YaRN RoPE Optimizations**: Applied YaRN RoPE rescaling to DeepSeek-V4 compressed attention (CSA/HCA) layers matching the HuggingFace configuration. Also added `rope_direct_position_freqs` to compute YaRN RoPE angles directly from position frequencies in 4D float32 without lookup tables, and added `rope_dot_pairwise` using a 4D block-skew contraction matrix to preserve rank-4 activations during pairwise rotation and eliminate layout copy overhead.
- **DiLoCo Distributed Training**: Added `split_mesh_along_axis` and `remove_mesh_axis_from_rules` to derive per-replica views by splitting meshes along the `diloco` axis and stripping the axis from logical rules, and introduced `diloco_bucketize_non_scanned` to optionally bucketize non-scanned parameter matrices across layer fragments along their longest unsharded axis to balance data transfer.

##### Post-Training

- **MaxText Training Engine Kernel & Gradient Architecture**: Separated forward-backward execution from running gradient accumulation into dedicated kernels donating sums in `grad_dtype`, divided gradients once by total denominators in float32, added `cast_grads_after_all_reduce`, refactored parameter freezing via `trainable_parameters_mask` with public `optimizers.get_path_mask_fn`, and introduced step guards (`skip_step_on_nan`) and spike protection (`skip_step_on_spikes`).
- **MaxText Training Engine Checkpointing & GRPO AOT Compilation**: Hardened checkpoint save/restore by migrating `MaxTextTrainingEngine` to Orbax v1 `training.Checkpointer` with explicit `checkpoint_dir` support, async save timeouts, and pinned-host optimizer leaf restoration into device memory; and added GRPO ahead-of-time (AOT) compilation with per-device HBM utilization reporting.
- **Tunix & vLLM Weight Synchronization**: Ported weight conversion and weight synchronization functionalities to align with Tunix APIs, supporting unrolled tensor rank expert detection, bidirectional plan validation, and target-free FP8 MoE rollout quantization.
- **Tunix Chunked Log-Probabilities & RL Configuration**: Wired up chunked log-probability computation (`skip_lm_head` and `compute_final_logits`) in `TunixMaxTextAdapter`, and declared `RLConfig.train_steps` as an explicit validated Pydantic field across RL workflows.
- **DeepSeek-V4 LoRA Support**: Added DeepSeek-V4 module paths to `lora_module_path.yml` covering attention projections, shared experts, and HCA/CSA compressor projections, and preserved lazily created LoRA parameters across per-layer rematerialization scans.
- **Tunix Distributed RL Trainer Alignment**: Updated `AbstractTrainingEngine` and `MaxTextTrainingEngine` to declare explicit argument signatures without `**kwargs` and migrated trainer imports to `tunix.dist_rl`.
- **DeepSeek-V4 SFT Chat Encoding**: Added native DeepSeek-V4 chat encoding and message formatting to SFT preprocessing in `maxtext/input_pipeline/encoding_dsv4.py`, supporting thinking-mode turn splitting and multi-turn tool calling across Grain and HuggingFace SFT pipelines.
- **vLLM Rollout Weight Sync & Conversion**: Added Decode Context Parallelism (DCP) weight synchronization for Qwen3.5 in `MaxTextVllmSampler` and `WeightConverter`, preserving user-configured tensor/expert parallelism overrides during rollout initialization, and added `rollout_weight_dtype` for target-free weight conversion.
- **RL Profiling & Managed ML Diagnostics**: Integrated the Tunix RL trainer with Tunix's per-role, invocation-counted profiler (`RLProfileConfig`) through the new `rl.profiler_start_invocation`, `rl.profiler_num_invocations`, `rl.profiler_timeout_secs`, and `rl.profiler_max_num_hosts` keys (the last also traces disaggregated sampler hosts on Pathways), producing one `<role>_invocation_<n>` trace per role. With `managed_mldiagnostics=true`, the trainer creates the Managed ML Diagnostics run before the `RLCluster`, uploads the trainer config (plus differing `sampler.*` keys on multi-slice topologies), and installs `MLDiagScalarBackend` as a metrics backend. Added `managed_mldiagnostics_metric_only_run` to create metric-only runs.
- **Decode Context Parallelism for vLLM**: Added Decode Context Parallelism (DCP) support for Qwen3.5 in `MaxTextForCausalLM` via the vLLM adapter.
- **Block-Diffusion Fine-Tuning**: Extended the block-diffusion objective to Continued Fine-Tuning (CFT) and completion-only Supervised Fine-Tuning (SFT), integrating with Tunix diffusion training and corrupting only configured supervision scopes while preventing future-prompt leakage.
- **Continuous Profiling**: Added the `enable_continuous_profiling` configuration flag across profilers and post-training pipelines (SFT, DPO, RL, and Distillation) to capture profiles for long-running workloads.

##### Multimodal

- **Wan 2.1 Diffusion Pipelines & Inference**: Added full diffusion inference pipelines (`wan_pipeline.py`), checkpoint conversion utilities (`to_maxtext_diffusers.py`), and a unified `sample.py` inference entrypoint for Wan 2.1 models, while promoting `diffusers` to shared base requirements across all environments.
- **Wan 2.1 Diffusion Transformer**: Implemented the Wan 2.1 Diffusion Transformer (DiT) model family under `src/maxtext/m3/models/wan/`, including the 3D causal VAE (`autoencoder_kl_wan.py`), UMT5 text encoder (`text_encoder_wan.py`), attention kernels, and ahead-of-time (AOT) cache support for `wan2.1-t2v-14b`.
- **Ming Whisper Audio Integration & Checkpoint Conversion**: Added audio input processing and inference preprocessing for Ming Whisper under `src/maxtext/multimodal/processor_ming.py`, and added HuggingFace audio checkpoint parameter mappings and golden logit verification utilities for Ming audio models.
- **Diffusion Schedulers & Multimodal VAE Processors**: Added M3 diffusion model configurations, continuous flow matching (`scheduling_flow_match.py`) and UniPC multistep schedulers (`scheduling_unipc_multistep.py`), multimodal VAE processors (`processor_vae.py`), and added `diffusers` to pre-training requirements for Wan 2.1 diffusion models.
- **Qwen3.5-9B Multimodal Support**: Enabled `use_multimodal=true` for Qwen3.5-9B by adding its Qwen3.5 vision-encoder (`vision_encoder_block: qwen3_5`) and MRoPE settings to `qwen3.5-9b.yml` and registering the model with the multimodal processor and decoder alongside the other Qwen3.5 variants.
- **Qwen3-VL Integration**: Added M3-style `qwen3-vl-2b` modeling implementation and layer correctness comparison tests.
- **Wan 2.1 Video Diffusion Scaffolding**: Added M3 architecture skeleton and module stubs for diffusion models and Wan 2.1 text-to-video (`wan2.1-t2v-14b`), including Diffusers schedulers and pipeline utilities.

##### Performance

- **Qwix Quantization & M3 Integration**: Added Qwix multi-pass quantization (`MultipassQtProvider`) to MaxText, introduced M3 precision and quantization transforms (`matmul_precision`), and enabled multi-pass Qwix quantization with default multi-device FSDP state sharding for M3 models.
- **DeepSeek-V3 671B FP8 TPU7x Recipes**: Added pre-training recipes for DeepSeek-V3 671B FP8 (FSDP + EP) on TPU7x targeting 2,048 chips (`2k`), 4,096 chips (`4k`), and 8,192 chips (`8k`) under `benchmarks/deepseek3_671b_tpu7x/`, featuring FP8 Splash Q/K, tuned GMM v2 tiles, and SparseCore all-reduce offload.
- **FSDP Weight Prefetch Optimizations**: Pinned FSDP prefetch all-gather and reduce-scatter collectives to SparseCore 1 on TPU7x via `jax.experimental.compute_on`, automatically registered `max_async_overlap_transform`, optimized FSDP prefetch under expert parallelism, supported host-offloaded layer inputs (`decoder_layer_input=offload`), and updated documentation ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)).
- **Muon Optimizer Support for Non-Leading Scan Axes**: Extended the Muon optimizer to support scanned parameters where `param_scan_axis != 1`, fixed flag handling, and added comprehensive unit test coverage.
- **Tensor-Axis Expert Parallelism (tp-as-ep)**: Added the `tp-as-ep.yml` custom mesh and sharding rule preset, sharding routed experts over `(expert, tensor)` to eliminate tensor-axis collectives from MoE blocks while retaining standard layouts for other layers ([custom mesh and rule](https://maxtext.readthedocs.io/en/latest/guides/optimization/custom_mesh_and_rule.html)).
- **Transformer Engine MoE Support & Fixed Routing Benchmarks**: Integrated Transformer Engine (TE) MoE block support for DeepSeek-V4 changes, and added fixed random-logit routing (`moe_benchmark_routing: fixed_random_logits`) to balance expert utilization during GPU Transformer Engine benchmarking without full router scoring overhead ([benchmark and performance](https://maxtext.readthedocs.io/en/latest/guides/optimization/benchmark_and_performance.html)).
- **Pipeline Parallelism under Explicit Sharding**: Enabled pipeline parallelism under `shard_mode=explicit`, deferring per-microbatch weight-gradient reductions in JAX using unreduced tags, applying PP-as-DP construction rules, and integrating explicit pipeline execution tests ([shard mode performance](https://maxtext.readthedocs.io/en/latest/guides/optimization/shard_mode_performance.html)).
- **Hy4 Indexer Activation Rematerialization**: Saved `topk_indices` across activation rematerialization boundaries via `checkpoint_name` in `Hy4Indexer`, allowing JAX dead-code elimination to prune redundant projections and top-k operations during backward passes.
- **Llama4-Maverick v5p-256 Expert Parallelism Recipe**: Switched the Llama4-Maverick v5p-256 benchmark recipe from FSDP32 x TP4 to FSDP8 x EP16 with dropless fallback, Pallas ragged-sort permute kernels, SparseCore collective offloading, and tuned Tokamax Splash and Megablox tiles.
- **M3 Named Scope Profiling**: Added `jax.named_scope` tracking across M3 modules and training loops to ensure NNX module and layer names appear distinctly in XProf and TPU execution profiles.
- **Native Microscaling (MX) FP8 and FP4 Training**: Added native MXFP8 and MXFP4 training support via `jax.nn.scaled_dot_general` in `src/maxtext/layers/quantizations.py`.
- **Transformer Engine GPU Kernels & Grouped GEMM**: Integrated Transformer Engine (TE) mHC Triton kernels for GPU and added an opt-in TE grouped GEMM backend (`use_te_grouped_gemm`) for sparse MoE execution with per-expert bias fusion.
- **FSDP Prefetch Inhomogeneous Block Overlap**: Extended `prefetch_fsdp_defer_grad_reduce_scatter` to inhomogeneous decoder blocks (`fsdp_prefetch_inhomogeneous.py`, e.g. Qwen3.5), overlapping each sub-layer's weight-gradient reduce-scatters with preceding sub-layer backward compute.
- **Training Memory Lifetime Reductions**: Released LM head logits cotangents together with input and weight cotangents via `tie_lm_head_cotangents` to prevent retaining `[batch, seq, vocab]` tensors across backward passes, and eliminated saving logits in the forward residual of cross-entropy loss computations.
- **Circular Pipeline Parallelism & BSW Schedule Overlap**: Overlapped circular pipeline FSDP collectives using a shifted Bidirectional Shift-Wheel (BSW) schedule that reorders prologue bubble iterations and single/mixed-slot phases to hide forward and backward all-gather and reduce-scatter communications behind independent compute; added carried `w_curr` optimization with `@jax.custom_vjp` to eliminate redundant all-gathers; introduced BSW phase-split, `pipeline_bsw_no_carry`, and compute-dtype options; and preserved cp-as-ep context sharding on MoE expert weights in BSW.
- **FSDP Weight Prefetching & Sub-Layer Double-Buffering**: Added sub-layer FSDP weight prefetching for inhomogeneous blocks (`fsdp_prefetch_inhomogeneous`) by overlapping sub-layer all-gathers and reduce-scatters across block boundaries; double-buffered gathered weights across sub-layer scan trips to eliminate loop-carry copies in Qwen3.5; supported FSDP weight prefetching under expert parallelism with co-sharded axes; reused Qwen3-Next nested block scanning for Qwen3.5 ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)); and eliminated MoE weight relayout transposes during FSDP prefetching via 2D flat routed-expert weights (`moe_flat_fsdp_weights`).
- **GPU Collective Overlap & cuDNN GMM Fusion**: Introduced a custom GPU scheduling pass (`gpu_collective_overlap_pass.py`) to enhance XLA latency-hiding scheduling using feedback-directed optimization (FDO) profiles, and added Transformer Engine MoE cuDNN GMM fusion overrides.
- **FSDP Weight Prefetching & Gathered Weight Caching**: Added `prefetch_fsdp_weights` for scanned NNX decoder layers using a `custom_vjp` double-buffering pipeline that overlaps layer k+1 weight all-gathers with layer k computation in forward and layer k-1 all-gathers during backward recomputation ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)); supported symmetric `jax.lax.scan(..., unroll=2)`; extended prefetching to honor layer-level rematerialization policies; and introduced `save_fsdp_gathered_weights` to retain gathered FSDP kernels in compute dtype across forward and backward passes.
- **Kernel-Order Weight Gradients & LM Head Optimization**: Introduced `weight_grad_in_kernel_order` in `DenseGeneral`, `lm_head_weight_grad_in_kernel_order`, and `dense_weight_grad_in_kernel_order` to route matmuls through `jax.sharding.auto_axes` under explicit sharding, allowing XLA to fold activation transposes into gradient matmuls and recover all-reduce to reduce-scatter fusion; contracted tied LM head logits directly over embedding feature axes (`einsum("...e,ve->...v")`) to eliminate redundant type casts and transposes; and added opt-in `lm_head_fsdp_as_vocab_tp` to shard untied LM heads along vocabulary dimensions using FSDP axes for small-batch efficiency.
- **Explicit Sharding Expansion & Performance Guide**: Onboarded GPT-3, GPT-OSS, Llama4, and Gemma 4 decoders to explicit sharding with loss parity against auto sharding (bit-for-bit at step 0 and under tensor parallelism, within bf16 reassociation tolerance thereafter), and published a comprehensive performance guide detailing HLO differences, step-time comparisons, and explicit sharding tuning flags ([optimization](https://maxtext.readthedocs.io/en/latest/guides/optimization.html), [shard mode performance](https://maxtext.readthedocs.io/en/latest/guides/optimization/shard_mode_performance.html)).
- **TransformerEngine MoE Sharding & Quantization**: Added TransformerEngine MoE checkpoint policies, exposed optional quantization before the TE MoE FSDP weight all-gather (`te_moe_quantize_before_fsdp_all_gather`), passed explicit mesh resources, and enabled configurable dispatch rematerialization (`te_moe_dispatch_remat_location`).
- **MoE Logical Sharding & 1D Expert Parallelism**: Expressed joint expert and FSDP placement with existing logical axes via the `expert-on-fsdp-ep` custom mesh and rules, and updated sharding configurations to support 1D expert parallelism.
- **Lineage DeepSeek-V3 Quantization & MLPerf Performance**: Introduced `fp8_full_splash_qk_e3_combine_per_hop` Lineage quantization combining FP8 Splash Attention Q/K with per-hop FP8 combine reduce-scatter; fused per-hop token absmax into SparseCore FP8 combine reduce-scatter; exposed FP8 Q/K Splash and Splash-skip flags; enabled async TensorCore ragged all-to-all in Lineage DeepSeek-V3; supported gradient accumulation (`gradient_accumulation_steps > 1`) with explicit `ragged_buffer_factor` overrides; enabled `warm_eval_input_reshard_before_run_start` and `eval_cache_prefill_in_background` by default in the `deepseek3-671b-lineage` recipe and set `use_stream_chunking: true` so Lineage Splash Attention skips the no-op segment mask on stream-chunked `c4_mlperf` training rows; supported fractional eval sharding (`0 < eval_per_device_batch_size < 1`) using expert axes as context parallelism; capped `mllog` `eval_samples` at the 1024-sequence validation set size and reported `fp8` for `lowest_numerical_precision_in_attn` when Splash Q/K FP8 is enabled; and removed `lineage_expert_permutation: "lpt"` from the default Lineage DeepSeek-V3 recipe.
- **TensorCore MoE Ragged Sort & Backward Quantization**: Enhanced TensorCore ragged sort with `[start, start+cap)` windowed routing, uint32 packed sorting, and `unique_indices` weight gathering, and fused MoE combine backward quantization prior to TC unsort-gather while skipping 3D DLHS zero-initialization.
- **Quantization & Qwix Optimizations**: Disabled Qwix weight-gradient matmul tiling by default via `qwix_tile_weight_grad_matmuls`, supported `use_sliced_mla_proj` with Qwix interception quantization by preserving dot-general interception across sliced projection kernels, and added a configuration flag to keep backward passes in BF16 for Q projections during quantized training.
- **Pre-Training Initialization Warmup**: Added `warmup_programs_in_init` to execute precompiled train and eval programs on synthetic batches during setup to warm JIT dispatch caches before timed execution, with options to skip dropless training warmup, and added `log_step_diagnostics` for step-level timing breakdown.
- **TensorCore Ragged Sort & 3D Layout Pipeline for Ring-of-Experts MoE**: Added a TensorCore ragged sort implementation for Ring-of-Experts MoE, applied MoE routing weights to activations alongside the ragged sort, maintained the sorted MoE token buffer in 3D layout through GMM v2 kernels, and enabled token all-gather and combine in the TensorCore kernels' native 3D layout.
- **In-Place MoE Gradient Accumulation**: Added `moe_accumulate_wi_dlhs` to accumulate `wi_0` and `wi_1` backward DLHS gradients in-place via `gmm_v2` `partial_sum` with fused DLHS scale, and introduced `moe_accumulate_chunk_wgrad` to accumulate weight gradients across token chunks in-place via `tgmm_v2` `partial_sum`.
- **GMM v2 Native Transpose RHS**: Added native `transpose_rhs` support to Tokamax GMM v2 block specs and tiled matmuls to consume expert weights in their existing layout and eliminate RHS layout copies.
- **FP8 Quantization**: Added `logits_proj_bwd_quant_calibration_method` allowing custom backward quantization calibration overrides for logits projections ([quantization](https://maxtext.readthedocs.io/en/latest/reference/core_concepts/quantization.html)), and added the `lineage_quantization` (`none` or `fp8_full`) option to support quantization for Lineage DeepSeek-V3 routed experts.
- **MLPerf DeepSeek-V3 Optimization**: Added the `fsdp-as-dp-for-attn-rf` custom mesh and sharding rule to shard MoE router weights on FSDP and overlap gradient communication with GMM backward execution ([custom mesh and rule](https://maxtext.readthedocs.io/en/latest/guides/optimization/custom_mesh_and_rule.html)), and added `warm_eval_input_reshard_before_run_start` and `eval_cache_prefill_in_background` flags to overlap eval input caching with initial training steps.

##### Checkpointing / Goodput

- **Dynamic Safetensors Loading & Multi-Host Sharding**: Fixed and optimized `source_checkpoint_layout=safetensors_dynamic` loading across gpt-oss, Qwen3.5, Qwen3-Next, and Gemma; shared the single-axis stacking rule (`tensor_handling.single_stack_axis`) between loaders and converters; sharded reads along the leading axis on multi-host runs for contiguous reads; and enabled dynamic safetensors loading across standalone entry points outside training restore.
- **Elastic Training Robustness & Batch Size Modes**: Added `elastic_global_batch_size_mode` (`"scaled"` or `"constant_padded"`) to keep global batch sizes invariant across elastic slice resizes via zero-segmentation row padding; recovered elastic training after losing the slice holding the default device by setting process-wide `jax_default_device` and re-raising slice-down errors as retryable `JaxRuntimeError`s; and switched elastic backend detection to generic feature-based attribute checks.
- **Colocated ArrayRecord Shard Caching**: Sharded ArrayRecord record counting across colocated hosts on the iterator's CPU mesh, caching pattern listings and shard counts in colocated sidecars to eliminate redundant GCS reads during startup and elastic resizes.
- **ML Goodput Monitoring & Logging Tools**: Used `get_goodput_job_name` in `setup_checkpoint_logger` to honor custom Goodput job name overrides when initializing Orbax CloudLogger, and added the `maxtext-goodput` agent skill for automated Goodput monitoring and dashboard analysis.
- **Pure-Dict NNX Checkpoints & M3 Sharding**: Added support for pure-dict NNX checkpoints without intermediate `'value'` wrapping dictionaries, and automated 1D NamedSharding across `fsdp`/`fsdp_transpose` for unpartitioned M3 variables in `model_creation_utils`.
- **Elastic Training Sharding & In-Memory Snapshots**: Enabled in-memory elastic snapshotting alongside colocated Python data input, sharded colocated elastic dataset iterators across hosts of the current mesh, and restricted incomplete elastic checkpoint cleanup strictly to GCS destinations when checkpointing is enabled to avoid removing valid checkpoints on local and persistent filesystems.
- **Orbax V1 Goodput Logging Integration**: Required `orbax-checkpoint>=0.12.8` to leverage public `logger` support in `orbax.checkpoint.v1.training.Checkpointer` and automated `RestoreStepStatistics` emission during `load_checkpointables()`, replacing private Orbax internal logger attachments.
- **In-Memory Snapshots for Elastic Training**: Wired up `elastic_backup_kind: snapshot` (the default) so elastic runs keep a copy of the train state and data-iterator position in pinned host memory every `elastic_snapshot_interval` steps (new, default 10) and restore from it when it is at least as recent as the latest checkpoint. Snapshot mode requires `dataset_type=grain` with `grain_use_elastic_iterator=True` (or synthetic data) and is rejected at config time with DiLoCo, `enable_rampup_batch_size`, or `colocated_python_data_input`; such runs must set `elastic_backup_kind: checkpoint`.
- **NNX & Flat MoE Checkpoint Resharding**: Updated `reshard_checkpoint.py` to build the abstract train-mode NNX model for the target mesh (restoring every weight training saves, including `MoEBiasVar`), support flat MoE layouts (`moe_flat_fsdp_weights=True`), read each stored chunk once instead of once per device to cut host memory on large meshes, and preserve each weight's stored dtype. `convert_deepseek_family_ckpt.py` gained `--weight_dtype keep` to retain source dtypes (e.g., DeepSeek-V3's float32 `e_score_correction_bias`).
- **Goodput Monitoring for RL & Distillation**: Instrumented the RL and Distillation trainers with ML Goodput recording and monitoring hooks (job start/end, TPU init, training preparation, and step start events via `GoodputTrainingHooks`), honoring the existing `enable_goodput_recording`, `monitor_goodput`, `goodput_job_name`, and `enable_pathways_goodput` flags, which are now also listed in `post_train/rl.yml`.
- **Multi-Tier Checkpointing Restore Documentation**: Documented procedures for restoring Multi-Tier Checkpointing jobs from specific backup checkpoints on Google Cloud Storage ([multi tier checkpointing](https://maxtext.readthedocs.io/en/latest/guides/checkpointing_solutions/multi_tier_checkpointing.html)).
- **Goodput Monitoring & Logging**: Integrated the Orbax v1 logger into Goodput monitoring, and added sliding window tracking for goodput metrics to accurately evaluate sustained throughput and performance trends over time.
- **Pathways Checkpointing**: Added opt-in colocated-Python checkpoint reads for Pathways single-controller runs across all parameter restoration paths (including metadata read) and introduced the `train_lib_tpu` build target.
- **Elastic Training**: Unified all elastic training modes to use `elastic_retry` as the single entry point.

##### Usability

- **Treescope Guide & Inspection Notebook**: Added documentation and an interactive tutorial notebook for inspecting attention masks on packed sequences with and without segment IDs using Treescope ([monitoring and debugging](https://maxtext.readthedocs.io/en/latest/guides/monitoring_and_debugging.html), [debug with treescope](https://maxtext.readthedocs.io/en/latest/guides/monitoring_and_debugging/debug_with_treescope.html)).
- **M3 Scan Support & Dependency Updates**: Added M3 scan support and bumped the required Flax version ([update dependencies](https://maxtext.readthedocs.io/en/latest/development/update_dependencies.html)).
- **Cluster Toolkit Benchmark Migration**: Migrated the MaxText benchmark runner and configurations from XPK to Cluster Toolkit (`gcluster`), adding `ClusterConfig` in `benchmarks/ctk_configs.py`, `gcluster job submit` orchestration with kubectl completion polling in `benchmarks/maxtext_ctk_runner.py`, and retaining backward-compatible XPK re-export shims; `benchmark_runner.py` gained `ctk`/`gcluster` subcommands with `--location`, `--compute_type`, `--topology`, and `--mount` flags.
- **Dependency Upgrades**: Upgraded `tokamax` to 0.0.16 for TPU environments (the GPU extra stays pinned at 0.0.14) ([install maxtext](https://maxtext.readthedocs.io/en/latest/install_maxtext.html)), raised the `orbax-checkpoint` floor to `>=0.12.8`, and raised `google-cloud-mldiagnostics` to `>=1.0.9`.
- **Decision Models & Scoring Harness**: Added `vllm_score` for JEV-style decision-making LLMs, enabling next-token probability distribution extraction, candidate continuation scoring, and batch evaluation ([tutorials](https://maxtext.readthedocs.io/en/latest/tutorials.html), [decision models](https://maxtext.readthedocs.io/en/latest/tutorials/decision_models.html), [inference](https://maxtext.readthedocs.io/en/latest/tutorials/inference.html)).
- **Configuration Support**: Updated `pyconfig` to accept configuration files with `.yaml` extensions alongside `.yml`.
- **Documentation & Guides**: Updated ReadTheDocs links across documentation and tutorial notebooks to point to default versioned builds via redirects.
- **Dependencies & Compatibility**: Updated pre-training dependency requirements to require `flax>=0.12.10` to ensure compatibility with JAX 0.11.2 ([update dependencies](https://maxtext.readthedocs.io/en/latest/development/update_dependencies.html)).

#### Bug Fixes

- Aliased `pltpu.reciprocal` to `pl.reciprocal` for vLLM TPU inference on JAX 0.11.0 so non-float32 query kernels do not fail with `AttributeError`.
- Fixed JetStream chat-template tokenization and encoding compatibility for HuggingFace `transformers>=5.0.0`.
- Fixed colocated Python ArrayRecord shard count exchange on Pathways by reading host count directly from reported shard count rows instead of inferring from mesh device process indices.
- Limited GCS glob listings in `gcs_glob_pattern` to the pattern's literal prefix, preventing multi-hour whole-bucket scans during GCS glob evaluations and elastic checkpoint recovery.
- Fixed PyPI and OS package vulnerabilities in MaxText Docker container images.
- Hardened reinforcement learning exact-format regex to eliminate catastrophic backtracking on adversarial or malformed generation sequences.
- Fixed vLLM KV-sharing cache writebacks where untouched sharing aliases overwrote donor caches on models with layer KV sharing (e.g., Gemma 4).
- Kept FSDP prefetch reduce-scatter minor-dimension padding unreduced to prevent `ShardingTypeError` under newer JAX.
- Fixed multi-host `reshard_train_state` with scanned NNX PRNG keys (`scan_layers=True`) under ZeRO-1 by moving typed keys as raw data to avoid multi-controller `ValueError` exceptions.
- Fixed Qwen3-Next shared expert gate under explicit sharding with tensor parallelism to resolve ambiguous sharding conflicts and `ShardingTypeError`.
- Masked left-padding tokens before conv1d in `Qwen3NextGatedDeltaNet` to prevent causal convolution bleed into real tokens, and guarded unsharded recurrent state casts against `NoneType` crashes.
- Fixed vLLM memory leak in `from_pretrained` by promptly releasing the restored NNX checkpoint tree during weight alignment, preventing redundant copies of MoE weights from persisting in device HBM.
- Fixed vLLM fused MoE weights under expert parallelism by packing gate and up projections into a `[gate | up]` layout to prevent corrupted decodes during EP rollout steps.
- Honored `remat_policy=none` across NNX decoder loops and scannable blocks (`DeepSeek4`, `Gemma4`, `Qwen3-Next`, `Qwen3.5`), resolving full-rematerialization fallbacks when `remat_policy` is `"none"` or `None` ([fsdp prefetch](https://maxtext.readthedocs.io/en/latest/guides/optimization/fsdp_prefetch.html)).
- Fixed two FP8 MoE training failures under JAX HiJAX unreduced lowering in `quantizations.py` and `megablox/ops.py`.
- Added fallback to `pkgutil.get_data` in `MaxTextConfig._load_mesh_config_from_yaml` to resolve custom mesh and rule YAML files when running MaxText from zipped archives.
- Read logical axis names directly in `from_pretrained` checkpoint alignment via variable `out_sharding` metadata to prevent ambient logical rules from causing incorrect weight repetition or alignment failures during vLLM and Tunix loading.
- Aligned Engram n-gram hashing and causal short convolution (`ShortConv`) with `DUAL_CHUNK_SWAP` Context Parallel load balancing, skipping halo exchanges for width-1 kernels and preserving hash tables as NumPy arrays under JIT.
- Fixed driver host OOM during Zero-1 train state resharding under Pathways single controller (`enable_single_controller=true`) by replacing host-staged `jax.device_put` with an on-device jitted identity reshard (`sharding.reshard_train_state`).
- Fixed out-of-memory errors during RL training on models with nested-scanned linear-attention layers by adding `local_layers` to `logical_axis_rules` in `post_train/rl.yml`, and added scanned-layer fallback support to direct-sync coverage validation for Tunix and vLLM rollouts.
- Fixed DeepSeek-V4 router projection precision by enabling `float32_gate_logits: true` in `deepseek4-284b.yml` and `deepseek4-tiny.yml` to match official fp32 gate projections.
- Fixed silent token dropping on the ragged all-to-all MoE path by wiring up in-layer dropless fallback (`moe_dropless_fallback=layer`) to honor worst-case receive buffers.
- Fixed GPU while-loop double-buffering when gradient accumulation is disabled (`gradient_accumulation_steps=1`) by applying the model loop unroll context to single-step training.
- Fixed lost training progress during elastic scale-ups by taking a snapshot immediately before the attempt is interrupted.
- Fixed colocated data iterator checkpoint persistence under Pathways by storing iterator state directly within the Orbax-managed checkpoint directory.
- Fixed Multi-Token Prediction (MTP) layer sharding under pipeline parallelism by applying `logical_axis_rules_pp_act_as_dp`, summed per-expert routing counts across microbatches for loss-free MoE bias updates, and honored user-configured `prng_impl`.
- Fixed scanned Qwen3-Next and Qwen3.5 decoder blocks raising `NotImplementedError` during vLLM decoding by properly routing per-layer attention metadata dictionaries to sub-layers during static unrolling.
- Fixed DeepSeek SFT loss masking zeroing out completion EOS tokens when `pad_token_id == eos_token_id` by remapping padding to `<｜▁pad▁｜>` during data preprocessing.
- Fixed `gmm_v2` reading uninitialized VMEM in RHS scale rows when `tile_k > size_k` on partial K tiles, preventing NaN accumulator poisoning in quantized and unquantized MoE execution.
- Fixed MoE execution on CPU backends by automatically bypassing TPU-specific Megablox Pallas kernels and falling back to `jax.lax.ragged_dot`.
- Fixed DeepSeek-V4 decode drifting from train-mode forward passes after padded prefill by deriving prefill true length from segment IDs in compressed attention, properly sizing compressed AR cache, and correcting sliding-window decode masks measured from token positions across DeepSeek-V4, Gemma2, and GPT-OSS.
- Fixed DeepSeek router numerics by applying SwiGLU input clamping (`mlp_activations_limit`) to shared experts, retaining float32 precision for routed gate bias (`bias_dtype`) and source non-bf16 tensors in `deepseek_dequantize.py`, and zero-initializing dropped token rows in combine ragged all-to-all when `ragged_buffer_factor > 0`.
- Fixed XLA arithmetic fusion breakage and numerical drift in Gemma4 under `ShardMode.AUTO` by strictly restricting physical `out_sharding` and explicit sharding constraints to `ShardMode.EXPLICIT`.
- Fixed `native_fp8_dot_general` quantization by using per-token activation scaling in `per_tensor` mode and properly skipping quantization for modules specified in `unquantized_modules`.
- Fixed `safetensors_dynamic` checkpoint loading keeping single-key weights (embedding, final norm, LM head) in the source checkpoint dtype instead of casting them to the target leaf's `weight_dtype`, and fixed `-Instruct` model names being stripped before the `HF_IDS` lookup (which silently loaded the base model's weights); exact model names are now required.
- Fixed TPU SparseCore collective offload stalls during gradient accumulation by applying the `_xla_loop_unroll_strategy="double-buffer"` attribute only on GPU hardware, preserving TensorCore `compute_on` collective placement on TPU.
- Fixed duplicated evaluation sequences when multiple eval hosts share a single C4 evaluation file in `tfds_data_processing_c4_mlperf.py`.
- Fixed `Profiler.deactivate()` raising `RuntimeError: No profile started` on early `StopTraining` teardown when profiling windows have already closed.
- Fixed distillation training by aligning `_train_step` signatures, slicing steps properly, and propagating `distill_beta` to the teacher model.
- Fixed `to_maxtext` conversion of scanned DeepSeek checkpoints (MoE gate-bias stacking and `MoEBiasVar`/`Tid2EidVar` key detection), added DeepSeek MTP-layer parameter mappings, and made Grain iterator worker cleanup robust in `multihost_dataloading.py`; migrated the DeepSeek end-to-end tests to `to_maxtext`.
- Fixed scheduled execution failures in the `dpo_qwen3_demo_no_eval.ipynb` example notebook.
- Fixed loss calculation zeroing the language model loss when indexer loss is disabled or unscaled (`indexer_loss_scaling_factor == 0`).
- Fixed DeepSeek-V4 logit checker forward pass execution under mesh JIT, token space decode assertion, and Linen side collection restoration (`Tid2EidVar`).
- Fixed post-training hooks swallowing non-`StopIteration` data loading exceptions, ensuring unexpected loader errors surface immediately ([#5523](https://github.com/AI-Hypercomputer/maxtext/issues/5523)).
- Fixed scanned decoders with inhomogeneous layer cycles silently dropping remainder layers or crashing when `num_decoder_layers` is not an exact multiple of `inhomogeneous_layer_cycle_interval`, raising an explicit `ValueError`.
- Fixed `gmm_v2` partial K tail handling when `tile_k` does not divide `size_k` by masking stale VMEM in the LHS operand, preventing NaN/Inf poisoning of the accumulator and block absmax quantization.
- Fixed MLPerf parallelism, precision, and config filename MLLog disclosure logging for Lineage DeepSeek-V3 runs.
- Fixed SFT evaluation invoking the loss function with `is_train=True`, ensuring dropout, MTP loss, and sparsity `batch_stats` updates are disabled during eval.

#### Deprecations

- Added automatic fallback resolution to `src/maxtext/configs/models/deprecated/` with a `DeprecationWarning` when loading deprecated model configuration files.
- Deprecated XPK launcher paths and scripts (`run_distill_xpk.sh`, `xpk_olmo3_7b_stage1.sh`, and `maxtext_xpk_runner.py`) in favor of Cluster Toolkit wrappers ([run maxtext via xpk](https://maxtext.readthedocs.io/en/latest/run_maxtext/run_maxtext_via_xpk.html)).
- Removed the `pallas_tpu_ops` dependency from MaxText.
- Migrated Flash Attention callers from deprecated Pallas Triton kernels in Tokamax to the pure Triton kernel implementation.
- Migrated SparseCore Pallas ragged gather-reduce kernels from `plsc.bitcast` to `lax.bitcast_convert_type` ahead of `plsc.bitcast` deprecation.
- Removed obsolete `force_on_policy_ratio` and `log_sampler_trainer_agreement` configuration flags from `RLSettings` following agreement fusion unification in Tunix.
- Removed experimental Lineage hooks from decoder, MTP, and MoE layers, and removed the `lineage_integration` configuration flag.
- Deprecated calling `from_config()` without explicit `rngs` and deprecated `models.transformer_as_linen` in favor of native Flax NNX module initialization.

### v0.2.5

#### Changes

##### Models

- **DeepSeek-V3 Lineage Integration**: Integrated Lineage DeepSeek-V3 (`dsv3.py`) into MaxText, storing routed expert output weights in Lineage's layout and sowing router bias updates along the `use_lineage` path.
- **DeepSeek-V4 & Multi-Token Prediction**: Supported DeepSeek-V4 checkpoint conversion and parameter mapping with 2D transposed shape alignment, added DeepSeek-V4 indexer loss, and implemented separate final normalization for Multi-Token Prediction (MTP).
- **Weaver Architecture**: Added Weaver Mixture-of-Transformers block and standardized Weaver model naming across configs.
- **Qwen3.5 & Qwen3-Next**: Added `qwen3.5-35b-a3b-fp8` and `qwen3.5-397b-a17b-fp8` model configs with HuggingFace parameter mapping and weight conversion, and optimized Qwen3-Next shared expert construction to only instantiate when `shared_experts > 0`.
- **Cosmos 3 Bring-Up**: Added model definitions and bring-up support for Cosmos 3 Nano and Cosmos 3 Super Reasoner.
- **Normalization Enhancements**: Added RMSNorm normalization layer support for Apple Envy decoder blocks and OLMo 3 MLP blocks (`DecoderBlockType.OLMO3`).
- **GPT-OSS Attention Sink**: Added attention-sink support for GPT-OSS models.
- **M3 Core Architecture**: Added m3 package scaffolding with architecture rules and layout verification tests, introducing m3 core RoPE implementation, mesh creation, and sharding rules.

##### Pre-Training

- **JAX Flash Attention Optimization**: Enhanced JAX Flash Attention kernel with a specialized high-performance execution path for long sequences (splitting at a 4,096 sequence length threshold).
- **DeepSeek-V4 CSA & Splash Attention**: Added fused Pallas TPU StreamIndex score kernel, QK attention head chunking for Compressed Self-Attention (CSA) memory reduction, and HCA static compilation for Splash Attention on DeepSeek-V4.
- **Context Parallelism (CP)**: Sharded GatedDeltaNet sequences under `ici_context_parallelism`, enabled native block-sparse execution for indexer masks under CP, removed all-to-all communication overhead from TSP/CP segmentation masks, and split embedding logical names in attention modules.
- **Multimodal RoPE (MRoPE)**: Eliminated redundant JAX recompilations in `get_mrope_input_positions` using inline NumPy operations, and normalized MRoPE position shapes for vLLM across hybrid cache utilities and embeddings.
- **DiLoCo Distributed Training**: Added comprehensive documentation and tutorials for DiLoCo pre-training ([core concepts](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts.html), [diloco](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/diloco.html), [tutorials](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials.html)), and migrated DiLoCo launch scripts and tutorials from XPK to Cluster Toolkit ([diloco pretraining](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html)).
- **Quantized Multi-Token Prediction**: Enabled quantized Multi-Token Prediction (MTP) for accelerated pre-training.

##### Post-Training

- **Reinforcement Learning (GRPO) Infrastructure**: Plumbed GRPO flags to `AgenticGRPOLearner`, added RL sequence packing and vLLM block-size configuration knobs, added `free_kv_cache_during_weight_sync`, `reward_num_workers`, and `gc_collect_after_weight_sync` settings, made `extract_answer` linear in response length, and added a Gemma 4 26B GRPO tutorial ([post training index](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/post_training_index.html), [rl gemma4 26b](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/rl_gemma4_26b.html), [rl gemma4 e4b](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/rl_gemma4_e4b.html)).
- **LoRA & Distillation Workflows**: Refactored LoRA resharding to modernize NNX variable access and graph traversal, migrated full fine-tuning scripts from TFDS to Grain ([full finetuning](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/full_finetuning.html)), added launch scripts and configs for Distillation Training, and integrated MaxText's trainer backend into a distributed GSM8K example.
- **vLLM Rollout Enhancements**: Added Mamba prefix caching for Qwen3 GDN layers in vLLM, indexed KV caches via `layer_name_to_kvcache_index` in the vLLM adapter, and implemented MoE 128-lane chunking and padding for GMM layout.

##### Multimodal

- **Multimodal SFT Pipeline**: Added Grain-based multimodal Supervised Fine-Tuning (SFT) data processing pipeline ([multimodal](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/multimodal.html)), end-to-end video SFT supporting variable frame sizes and durations, and ChartNet SFT configuration with string response handling in multimodal input pipelines.
- **Omni Pipeline & Qwen3-VL Inference**: Added custom multimodal processor and end-to-end pipeline for Omni multimodal models, and enabled `vllm_decode` inference support for Qwen3-VL ([inference](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/inference.html)).

##### Performance

- **Explicit Sharding & ZeRO-1 Expansion**: Onboarded explicit sharding and ZeRO-1 gradient accumulation across Qwen3.5, Qwen3-Next, Qwen3, Qwen2, Kimi-K2, Mistral, Mixtral, and Gemma model families; supported partitioned optimizer state sharding propagation and MaskedNode filtering in ZeRO-1; deferred data-parallel gradient all-reduce to `update()` under GA with backward cotangents scaled to GA=1.
- **Sharded Muon Optimizer**: Integrated a sharding-aware, distributed Muon optimizer into MaxText with generalized weight dimension extraction, support for Qwen3 and GPT-OSS MoE blocks, and a configuration flag to govern applying Muon to MoE routers.
- **FP8 Quantization & Dequantization**: Implemented an FP8 weight-only dynamic dequantization engine with direct FP8 and scale tensor ingestion in `to_maxtext`, native FP8 inference (`serve_fp8_weight`) for DenseGeneral and GMM v2, weight-gradient-arm cotangent calibration (`drhs_grad_quantization_calibration_method`), quantized logits projection ([quantization](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/quantization.html)), pre-quantized weights for TPU inference fused MoE kernels, and options to keep MoE router projections unquantized for stability ([moe configuration](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/moe_configuration.html), [quantization](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/quantization.html)).
- **Quantized Ring-of-Experts Pipeline**: Enabled token-quantized all-gather pipelines with Ring of Experts and added quantized all-gather for the Ring of Experts combine backward ([moe configuration](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/moe_configuration.html), [quantization](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/quantization.html)).
- **MoE Dropless Fallback & Buffer Resilience**: Implemented configurable MoE dropless fallback (`moe_dropless_fallback: None|step|layer`) with memory-neutral step fallback, first-phase ragged buffers, host-driven step replay retry mechanisms for buffer overflows, evaluation-specific buffer scaling (`eval_ragged_buffer_factor`), and evaluation tile sizes and QKV layouts ([moe configuration](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/moe_configuration.html)).
- **MoE Routing & Kernel Optimizations**: Added dense custom VJPs for router top-k selection (eliminating backward scatters), optimized top-2 expert group score computation, aligned sigmoid-router auxiliary losses and expert bias updates with Megatron-LM, added collective psum reductions for expert bias load balancing, and supported extracting and replaying router expert decisions between inference and training ([moe configuration](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/moe_configuration.html)).
- **MoE Kernels & Sharding**: Integrated TransformerEngine (TE) MoEBlock, supported Tokamax GMM v2 heuristic tiling functions, forwarded TPU inference MoE kernel knobs, saved routed expert inputs across remat boundaries via `moe_x_sorted`, added nested scanning over hybrid attention with per-layer remat in Qwen3-Next, and added explicit tracking for `shard_embed_moe_on_fsdp` ([moe configuration](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/moe_configuration.html)).
- **SparseCore & Pallas Accelerations**: Added `moe_pin_sparse_core_all_gathers` to offload FSDP and Expert Parallel all-gathers to SparseCores, lowered `plsc.bitcast` to `tpu.bitcast` when layout passes are enabled, and refactored the MaxText mHC kernel to utilize `emit_pipeline`.

##### Checkpointing / Goodput

- **Orbax v1 Checkpointing**: Refactored MaxText's checkpointing architecture to natively utilize the Orbax v1 API (retiring legacy v0 implementations), added dequantize-on-load parameter restoration, and added support for restoring checkpoint weights stored outside the standard `"params"` collection.
- **Goodput & Pathways Persistence**: Added `goodput_job_name` configuration option for Goodput monitoring, registered Pathways persistence array handlers with bounded host staging, and introduced standalone checkpointer benchmarking loop features and configuration flags.
- **Checkpointing Documentation**: Migrated multi-tier and emergency checkpointing guides from XPK to Cluster Toolkit ([emergency checkpointing](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/checkpointing_solutions/emergency_checkpointing.html), [multi tier checkpointing](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/checkpointing_solutions/multi_tier_checkpointing.html)).

##### Usability

- **MLPerf Training Compliance & Optimizations**: Added full MLPerf training logging compliance, accelerated step-0 initialization time via per-file `c4_mlperf` train sharding and data-free setup, added host-local eval batch caching, implemented continuous stream chunking for C4 MLPerf datasets, and added the `dsv3-mlperf-4k` custom mesh and sharding rule.
- **Data Pipeline Enhancements**: Added Megatron MMap data format support for Grain data loaders with an integrated mmap index builder ([data input pipeline](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/data_input_pipeline.html), [data input grain](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/data_input_pipeline/data_input_grain.html), [data input megatron mmap](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/data_input_pipeline/data_input_megatron_mmap.html)), allowed Grain to ingest TFDS configurations, optimized data input pipelines for evaluation, and set default `dataset_type` to `synthetic`.
- **Documentation & Cluster Toolkit Migration**: Migrated core navigation, getting started, and execution guides from XPK to Cluster Toolkit ([getting started](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/getting_started.html), [install maxtext](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/install_maxtext.html), [architecture overview](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/architecture/architecture_overview.html)), updated container image registry references from GCR to Artifact Registry ([run maxtext elastic training](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/run_maxtext/run_maxtext_elastic_training.html), [run maxtext via pathways](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/run_maxtext/run_maxtext_via_pathways.html), [lora on multi host](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/lora_on_multi_host.html)), and published TPU pre-training and post-training Docker images for MaxText in the build tutorial ([build maxtext](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/build_maxtext.html)).
- **Dependencies & Developer Tooling**: Upgraded JAX dependencies to 0.11.1 ([update dependencies](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/development/update_dependencies.html)), Tokamax to 0.0.14, and DrJAX to 0.2.1; added custom GCS path support for ML Diagnostics telemetry; added Gemini CLI development skills; streamlined multi-worker XLA dumping (`--dump_xla_all_hosts`); and defined default rule constants in `types.py` with base configuration parity testing.

#### Bug Fixes

- Fixed FP8 and quantized MoE numerical paths across dense and sparse matmul implementations.
- Fixed MoE weight tracking, vLLM HBM memory allocation, and restored `wo` in Tunix's zero-pad key set during RL rollouts.
- Fixed RLConfig mesh initialization AttributeError and resolved defects on the Tunix adapter and engine packing path.
- Fixed vLLM sampler initialization failures and corrected `cache_heads` and `paged_kv_heads` logical axis order in `vllm.yml`.
- Unblocked Qwen3.5 hybrid decode through the vLLM adapter and fixed the standalone torchax converter for TPU inference rollouts.
- Fixed standalone checkpointer restore loop to use Orbax v1 and ensured fatal checkpointing errors raise `RuntimeError`.
- Resolved Pyrefly typing errors related to JAX scalar types across trainers and Megablox kernels.
- Derived `cp_size` dynamically from active logical axis rules and computed local block padding for dynamic Splash indexer masks under Context Parallelism.
- Fixed GDN Mamba block table indexing under prefix caching and resolved argument mismatches in compact Mamba block override calls.
- Fixed dropped routing-weight gradients in `ring_ragged_unsort` and aligned dropless-replay remat overrides with the NNX decoder.
- Configured layout passes on SparseCore Pallas ragged gather and ragged gather-reduce kernels.
- Eliminated XLA backward adjoint interior padding in `reorder_sequence`.
- Fixed duplicate XLA compilation of `jit(train_step)`.
- Fixed vocab tiling hidden-state cotangent scaling.
- Fixed FP8 custom-gradient state overwrite during NNX training.
- Fixed NNX throughput regression when running with `scan_layers=False`.
- Fixed XLA fusion breakage and numerical drift in Qwen3 under AUTO sharding mode.
- Fixed edge cases in `AttentionOp.generate_attention_mask` for DeepSeek-V4 compressed attention across chunked prefill, packed sequences, and standalone environments.
- Fixed Qwen3-VL tokenizer type mismatch and resolved Grain `IterDataset` crashes on multimodal data.
- Ensured `weight_dtype` is propagated correctly in Qwen3-Next sparse MoE shared expert gate.
- Fixed EOS token detection and model routing for Qwen vision models in multimodal evaluation.
- Fixed GCS path resolution by skipping redundant `exists()` checks on Google Cloud Storage paths.
- Allowed warm starts from `load_parameters_path` without requiring checkpointing enabled.
- Fixed MoE Data Parallel reduce-scatter and logical axis sharding in the vLLM serving path.
- Fixed Ahead-Of-Time (AOT) compilation for ragged kernels and supported internal compilation and orchestration workflows.
- Fixed C4 MLPerf evaluation input pipeline handling for fractional evaluation batch sizes.
- Resolved Grain dataloader starvation and process leak on slice recovery.
- Fixed chat template formatting and SFT prompt/completion masking for Gemma 4 reasoning.
- Fixed `ImportError` on optional `tensorflow_text` in post-training workflows.
- Explicitly set `enable_checkpointing` when loading state in DiLoCo tests.
- Fixed `AttributeError` in MHC-lite during shape evaluation and sharding construction.
- Fixed inference query head rule mapping and aligned QKV batch dimensions for cuDNN flash attention.

#### Deprecations

- **Flax Linen Removal**: Removed legacy Flax Linen module code, dead code, and shared-primitive imports, deprecating and removing `pure_nnx`, `enable_nnx`, and `pure_nnx_decoder` configuration flags, Linen decoder/attention layers, and `*_as_linen` model wrappers across trainers, inference dispatch, quantization, and sharding ([distillation](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/distillation.html), [knowledge distillation](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/knowledge_distillation.html), [lora](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/lora.html)).
- Replaced deprecated `google-cloud-sdk` package with `google-cloud-cli` in Dockerfiles ([run maxtext via xpk](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/run_maxtext/run_maxtext_via_xpk.html), [rl on multi host](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/rl_on_multi_host.html), [sft on multi host](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/posttraining/sft_on_multi_host.html)).
- Made TensorFlow an optional dependency in requirements ([update dependencies](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/development/update_dependencies.html), [data input tfds](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/guides/data_input_pipeline/data_input_tfds.html), [install maxtext](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/install_maxtext.html)).

### v0.2.4

#### Changes

- **Flax NNX Migration**: Enabled `pure_nnx`, `enable_nnx`, and `pure_nnx_decoder` configurations by default ([PR #3526](https://github.com/AI-Hypercomputer/maxtext/pull/3526)), migrating MaxText primarily on Flax NNX ([PR #2885](https://github.com/AI-Hypercomputer/maxtext/pull/2885)).

- **Dependency Upgrades**: Upgraded JAX to version 0.10.2 for pre-training and 0.11.0 for post-training.

- **Model Support & Architecture**:

  - **DeepSeek-V4**: Full model integration, decoders, and configuration stack ([PR #4153](https://github.com/AI-Hypercomputer/maxtext/pull/4153)), added HyperHead, aligned Sinkhorn implementation ([PR #4337](https://github.com/AI-Hypercomputer/maxtext/pull/4337)), and added checkpoint conversion support ([PR #4336](https://github.com/AI-Hypercomputer/maxtext/pull/4336)). See the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) for more details.
  - **Qwen3-VL**: Added support for Qwen3-VL models ([PR #4293](https://github.com/AI-Hypercomputer/maxtext/pull/4293), [PR #4517](https://github.com/AI-Hypercomputer/maxtext/pull/4517)) and Qwen3-VL-4B ([PR #4263](https://github.com/AI-Hypercomputer/maxtext/pull/4263)).
  - **Apple Envy MoE**: Added model configurations and support for Apple Envy Switch architectures.
  - **Chunked MoE**: Added chunked MoE support via `num_moe_token_chunks` to reduce memory footprint ([PR #4499](https://github.com/AI-Hypercomputer/maxtext/pull/4499)).
  - **Block Diffusion**: Added block-diffusion pre-training support ([PR #4776](https://github.com/AI-Hypercomputer/maxtext/pull/4776)), model-independent block corruption utilities ([PR #4737](https://github.com/AI-Hypercomputer/maxtext/pull/4737)), and causal-block attention across Dense, Splash, and Tokamax kernels ([PR #4743](https://github.com/AI-Hypercomputer/maxtext/pull/4743)).

- **LoRA & QLoRA**: Added native LoRA and QLoRA support for Gemma4, Gemma3, Qwen3, and Llama3, along with interactive tutorials ([PR #3969](https://github.com/AI-Hypercomputer/maxtext/pull/3969), [PR #4265](https://github.com/AI-Hypercomputer/maxtext/pull/4265), [PR #4068](https://github.com/AI-Hypercomputer/maxtext/pull/4068), [PR #3968](https://github.com/AI-Hypercomputer/maxtext/pull/3968), [PR #3970](https://github.com/AI-Hypercomputer/maxtext/pull/3970), [PR #4417](https://github.com/AI-Hypercomputer/maxtext/pull/4417)).

- **Context Parallelism (CP), Ring Attention**:

  - Added Ulysses and USP CP strategy and packing ([PR #4687](https://github.com/AI-Hypercomputer/maxtext/pull/4687), [PR #4825](https://github.com/AI-Hypercomputer/maxtext/pull/4825), [PR #4836](https://github.com/AI-Hypercomputer/maxtext/pull/4836)), Tokamax load-balanced Ring Attention ([PR #4266](https://github.com/AI-Hypercomputer/maxtext/pull/4266), [PR #4537](https://github.com/AI-Hypercomputer/maxtext/pull/4537), [PR #4622](https://github.com/AI-Hypercomputer/maxtext/pull/4622)), and sequence packing for USP and All-Gather CP ([PR #4230](https://github.com/AI-Hypercomputer/maxtext/pull/4230), [PR #4887](https://github.com/AI-Hypercomputer/maxtext/pull/4887)).
  - DeepSeek MoE & MLA: Added Ring Attention with DSA Sparse Indexer [PR #4767](https://github.com/AI-Hypercomputer/maxtext/pull/4767), auxiliary loss-free and sequence-wise load balancing [PR #4753](https://github.com/AI-Hypercomputer/maxtext/pull/4753), MLA QK head chunking [PR #4564](https://github.com/AI-Hypercomputer/maxtext/pull/4564), optimized generate_mask [PR #4437](https://github.com/AI-Hypercomputer/maxtext/pull/4437), and Approximate Top-K [PR #4243](https://github.com/AI-Hypercomputer/maxtext/pull/4243).
  - Positional Embeddings: Added YaRN RoPE config [PR #4238](https://github.com/AI-Hypercomputer/maxtext/pull/4238), standardized MRoPE to BS3 convention for multimodal training [PR #4709](https://github.com/AI-Hypercomputer/maxtext/pull/4709), and fixed Qwen3.5 partial rotary factor handling.
  - Kernels & Megacore: Added configurable attention_for_vit kernels [PR #4232](https://github.com/AI-Hypercomputer/maxtext/pull/4232) and enabled Megacore for Splash Attention dkv backward [PR #4755](https://github.com/AI-Hypercomputer/maxtext/pull/4755).

- **Quantization & Performance**: Added FP4 [E2M1] ([PR #4495](https://github.com/AI-Hypercomputer/maxtext/pull/4495)) and experimental attention quantization ([PR #4487](https://github.com/AI-Hypercomputer/maxtext/pull/4487)); enabled TE Collective GEMMs ([PR #4470](https://github.com/AI-Hypercomputer/maxtext/pull/4470)) and overlap ([PR #4307](https://github.com/AI-Hypercomputer/maxtext/pull/4307)), MoE comms with collective matmul ([PR #4295](https://github.com/AI-Hypercomputer/maxtext/pull/4295)), Tokamax GMM v2 ([MoE configuration guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md)), and double-buffered inner scans during gradient accumulation ([PR #4316](https://github.com/AI-Hypercomputer/maxtext/pull/4316)).

- **Checkpointing**: Added support for Multi-tier checkpointing in Pathways.

- **Goodput & Elasticity**:

  - Added Goodput support for Pathways Elasticity & Slice Efficiency, including `record_slice_state()` to query live slice counts ([PR #4840](https://github.com/AI-Hypercomputer/maxtext/pull/4840)).
  - Implemented checkpoint-based elasticity using set-based slice tracking ([PR #4245](https://github.com/AI-Hypercomputer/maxtext/pull/4245)).

- **Post Training**:

  - Added `reward_functions_path` and `reward_functions` CLI knobs for custom rewards ([PR #4149](https://github.com/AI-Hypercomputer/maxtext/pull/4149)) to RL training.
  - Updated tutorials with `AgenticGRPOLearner` for async RL training ([PR #4181](https://github.com/AI-Hypercomputer/maxtext/pull/4181)) and added GRPO Gemma4-e4b tutorial ([PR #4427](https://github.com/AI-Hypercomputer/maxtext/pull/4427)).
  - Added RL support for Qwen3 30B and GPT-OSS 20B. See the [Qwen3 30B RL tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.4/tutorials/posttraining/rl_qwen3_30b.html) and [GPT-OSS 20B RL tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.4/tutorials/posttraining/rl_gptoss_20b.html) for recipes.
  - Added support for DPO along with tutorials ([PR #4362](https://github.com/AI-Hypercomputer/maxtext/pull/4362)).

- **Usability & Infrastructure**:

  - Added wandb logging support ([PR #3053](https://github.com/AI-Hypercomputer/maxtext/pull/3053)).
  - Added Hugging Face Grain streaming integration and onboarding guide ([PR #4486](https://github.com/AI-Hypercomputer/maxtext/pull/4486)).
  - Added Simple-evals runner support for gpt-oss model family ([PR #4644](https://github.com/AI-Hypercomputer/maxtext/pull/4644)).
  - Added scripts to run vanilla DiLoCo on MaxText ([PR #4095](https://github.com/AI-Hypercomputer/maxtext/pull/4095)).
  - Added option to enable on-demand profiling server in ML Diagnostics ([PR #4131](https://github.com/AI-Hypercomputer/maxtext/pull/4131)).

#### Bug Fixes

- **Post-Training**:

  - Resolved Gemma 3/4 RL rollout gibberish issue by unrolling scanned weights for vLLM adapter ([PR #4536](https://github.com/AI-Hypercomputer/maxtext/pull/4536), [PR #4519](https://github.com/AI-Hypercomputer/maxtext/pull/4519), [PR #4404](https://github.com/AI-Hypercomputer/maxtext/pull/4404)).
  - Fixed RL LR schedule defaults ([PR #4225](https://github.com/AI-Hypercomputer/maxtext/pull/4225)), added `drop_remainder=True` to prevent shape mismatches on tail batches during GRPO training ([PR #4252](https://github.com/AI-Hypercomputer/maxtext/pull/4252)) and resolved Qwen3.5 MRoPE/Kv-cache rollout issues ([PR #4177](https://github.com/AI-Hypercomputer/maxtext/pull/4177)).

- **Compilation**:

  - Fixed double-compilation in `train_step` by matching input sharding ([PR #4174](https://github.com/AI-Hypercomputer/maxtext/pull/4174)).
  - Truncated out_sharding on extra pspec dimensions ([PR #4769](https://github.com/AI-Hypercomputer/maxtext/pull/4769)) and restricted GMM quantization to fp8_full ([PR #4842](https://github.com/AI-Hypercomputer/maxtext/pull/4842)).

- **Model-Specific Fixes**:

  - Qwen3.5: Applied partial MRoPE for Qwen3.5 ([PR #4764](https://github.com/AI-Hypercomputer/maxtext/pull/4764)).
  - Mixtral: Fixed EP throughput via configurable expert-axis batch sharding ([PR #4179](https://github.com/AI-Hypercomputer/maxtext/pull/4179)).

- **NNX, MoE & MTP**:

  - Resolved silent zero-loss ([PR #4525](https://github.com/AI-Hypercomputer/maxtext/pull/4525)) and targets_segmentation bugs ([PR #4756](https://github.com/AI-Hypercomputer/maxtext/pull/4756)) in Multi-Token Prediction (MTP).
  - Preserved scanned layer intermediates for MoE load-balancing loss in NNX ([PR #4829](https://github.com/AI-Hypercomputer/maxtext/pull/4829)).
  - Relanded Qwix quantization on NNX ([PR #4198](https://github.com/AI-Hypercomputer/maxtext/pull/4198)) and fixed Qwix LoRA mesh sharding ([PR #4866](https://github.com/AI-Hypercomputer/maxtext/pull/4866)).

#### Deprecations

- **Tensor Transpose Parallelism Removed**: Completely removed the `tensor_transpose` physical mesh axis and deleted `ici_tensor_transpose_parallelism` and `dcn_tensor_transpose_parallelism` configuration options.
- **Flax Linen Deprecation Warning**: Flax Linen is now deprecated in favor of Flax NNX; running with `pure_nnx=False` or `enable_nnx=False` will issue a deprecation warning.

### v0.2.3

#### Changes

- Upgraded JAX to version 0.10.0 for pre-training and 0.10.1 for post-training.
- **New vLLM-Powered Evaluation Framework**: Introduced an eval framework for running lm-eval, evalchemy, and custom benchmarking against MaxText checkpoints. See the [evaluation guide](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/guides/eval_framework.html) for details.
- Added support for pre-training new models:
  - **Qwen3.5**: Qwen3.5 35B & 397B is now [supported](https://github.com/AI-Hypercomputer/maxtext/blob/d938b91acaa3baaaf32956e21677bd29e14549a1/tests/end_to_end/tpu/qwen/moe/run_qwen_moe.md).
  - **Qwen3-Omni**: Support for multimodal SFT ([PR #3863](https://github.com/AI-Hypercomputer/maxtext/pull/3863)).
- **Direct Preference Optimization (DPO/ORPO) Support**: Full support for DPO and ORPO alignment pipelines. See the [DPO tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/tutorials/posttraining/dpo.html) for details.
- **Reinforcement Learning (RL) Recipe**: Added a pre-configured [RL recipe for Qwen3-30b-a3b](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/tutorials/posttraining/rl_qwen3_30b.html).
- **Iterative Quality Monitoring (RL)**: Added intermediate evaluation hooks to automatically run quality benchmarks during RL training (every `eval_interval` steps), optimized with a new `eval_batch_size` configuration knob.
- **Developer Extensibility**: Added `dataset_processor_path` CLI knob for custom dataset integration, and refactored shared post-training hooks to simplify custom SFT, DPO, and RL workflow development.
- **Generalized Learn-to-Init (LTI) for Distillation**: Enhanced post-training distillation capabilities with generalized LTI support.
- Added support for recording elastic goodput events during training to track efficiency ([PR #3901](https://github.com/AI-Hypercomputer/maxtext/pull/3901)).
- **Installation Updates**: Updated the `[tpu-post-train]` installation command to require `UV_TORCH_BACKEND=cpu`(see [Installation Guide](install_maxtext.md)).
- **Zero1 AOT Compilation**: Added zero1 support to Ahead-Of-Time (AOT) compilation in train compile, improving compilation capabilities for zero1 config.
- **MoE Performance Optimization**: Integrated ragged gather reduce into Mixture of Experts (MoE) layers to optimize memory and performance by replacing ragged scatter and supporting backward pass.
- Added [E2E scripts](https://github.com/AI-Hypercomputer/maxtext/tree/main/tests/end_to_end/tpu/gemma3/4b) to run checkpoint conversion, pre-training and post-training (SFT, RL) with Gemma3-4B model.
- **Bug Fixes and Usability Enhancements**:
  - **Attention Masking Fix in RL**: Fixed an issue in `TunixMaxTextAdapter` where queries at non-pad positions could attend to pad-position keys during training, which was corrupting log-probabilities and affecting GRPO training reward trajectories ([PR #4016](https://github.com/AI-Hypercomputer/maxtext/pull/4016)).
  - **JAX/NNX Gradient Mutation Fix**: Refactored post-training loops (`train_distill`, `train_sft`, `train_rl`) to use `jax.value_and_grad` with explicit NNX state split/merge instead of nesting `nnx.value_and_grad` inside `nnx.jit` ([PR #3652](https://github.com/AI-Hypercomputer/maxtext/pull/3652)).
  - **Qwen3-MoE Checkpoint Conversion**: Fixed checkpoint conversion issues for Qwen3-MoE models ([PR #3868](https://github.com/AI-Hypercomputer/maxtext/pull/3868)).
  - **Duplicate Configuration Failures Fix**: Allowed identical config overrides and handled configuration exceptions cleanly ([PR #3933](https://github.com/AI-Hypercomputer/maxtext/pull/3933)).
- **Documentation Improvements**: Updated [Getting started](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/getting_started.html) guide, including new guides for the [evaluation framework](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/guides/eval_framework.html) and the [DPO tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/tutorials/posttraining/dpo.html).

#### Deprecations

- Deleted [legacy DPO implementation](https://github.com/AI-Hypercomputer/maxtext/pull/3997) in favor of the integrated [DPO trainer](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/tutorials/posttraining/dpo.html).
- Removed stack trace collection feature.

### v0.2.2

#### Changes

- Upgraded JAX to version 0.9.2, improving support for both pre-training and post-training.
- Introduced simplified APIs for accessing MaxText models.
- Included [maxtext_with_gepa.ipynb](https://github.com/AI-Hypercomputer/maxtext/blob/3c7d8d27864fc12cccac07786f02bd0e5262c982/src/maxtext/examples/maxtext_with_gepa.ipynb), a new notebook demonstrating AIME prompt optimization using the GEPA framework within MaxText.
- Added support for Kimi-K2 models and the MuonClip optimizer. Users can explore this with the [kimi-k2-1t](https://github.com/AI-Hypercomputer/maxtext/blob/fa5b5ebf9a8e4f7a33bd88eae051dc21f3147791/src/maxtext/configs/models/kimi-k2-1t.yml) config (see [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/fa5b5ebf9a8e4f7a33bd88eae051dc21f3147791/tests/end_to_end/tpu/kimi/Run_Kimi.md) for details).
- Kimi-K2-Thinking, Kimi-K2.5 (text), and Kimi-K2.6 (text) are now supported. See [Run_Kimi.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/kimi/Run_Kimi.md#quantized-variants-k2-thinking-k25-k26) for details.
- [DeepSeek-V3.2](https://arxiv.org/pdf/2512.02556) is now supported, including DeepSeek Sparse Attention for handling long contexts. Use the [deepseek3.2-671b](https://github.com/AI-Hypercomputer/maxtext/blob/20d93f62a91899dbbb8f23562973d75104411d3a/src/maxtext/configs/models/deepseek3.2-671b.yml) config to try it out (refer to the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/20d93f62a91899dbbb8f23562973d75104411d3a/tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) for more information).
- Support has been added for Gemma 4 multi-modal models (26B MoE and 31B dense). These can be used with the [gemma4-26b](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/src/maxtext/configs/models/gemma4-26b.yml) and [gemma4-31b](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/src/maxtext/configs/models/gemma4-31b.yml) configs. See [Run_Gemma4.md](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/tests/end_to_end/tpu/gemma4/Run_Gemma4.md) for further details.
- Support has been added for Gemma 4 inference using [MaxText on vLLM plugin](tutorials/inference.md).
- Enhanced RL capabilities with support for the `open-r1/OpenR1-Math-220k` dataset and `nvidia/OpenMathReasoning`.
- Added more evaluation modes for RL like majority voting and pass@1 estimation.
- Sync weights to vllm prior to pre RL evaluation.
- More robust usage of math-verify in RL.
- MaxText's Supervised Fine-Tuning (SFT) now supports non-instruct models.
- Added support for tensor parallelism using the Fused MoE kernel for MaxText on vLLM inference.
- Added support for MaxText to vllm converters for Qwen3 and Gemma4 family of models.
- [validate_converter.py](https://github.com/AI-Hypercomputer/maxtext/blob/472f53b70089e661be399ad3905c05a53a172ec5/src/maxtext/integration/vllm/torchax_converter/validate_converter.py#L108) now runs on multislice environment to test larger models with utilities to compare maxtext and vllm weights.

#### Deprecations

- Legacy `MaxText.*` shims have been removed. Please refer to [src/MaxText/README.md](https://github.com/AI-Hypercomputer/maxtext/blob/0536605a8ca116087ed93178433a67e905be566c/src/MaxText/README.md) for details on the new command locations and how to migrate.
- Sequence parallelism has been deprecated, please use context parallelism instead.
- The flag `expert_shard_attention_option` is deprecated, use `custom_mesh_and_rule=ep-as-cp` for the same functionality.

### v0.2.1

#### Changes

- Use the new `maxtext[runner]` installation option to build Docker images without cloning the repository. This can be used for scheduling jobs through Cluster Toolkit on GKE. See the [MaxText installation instructions](build-docker) for more info.
- Config can now be inferred for most MaxText commands. If you choose not to provide a config, MaxText will now [select an appropriate one](https://github.com/AI-Hypercomputer/maxtext/blob/9e786c888cc7acdfc00a8f73064e285017e80b86/src/maxtext/configs/pyconfig.py#L51-L67).
- Configs in MaxText PyPI will now be picked up without storing them locally.
- New features from DeepSeek-AI are now supported: Conditional Memory via Scalable Lookup ([Engram](https://arxiv.org/abs/2601.07372)) and Manifold-Constrained Hyper-Connections ([mHC](https://arxiv.org/abs/2512.24880)). Try them out with our [deepseek-custom](https://github.com/AI-Hypercomputer/maxtext/blob/9e786c888cc7acdfc00a8f73064e285017e80b86/src/maxtext/configs/models/deepseek-custom.yml) starter config.
- MaxText now supports customizing your own mesh and logical rules. Two examples guiding how to use your own mesh and rules for sharding are provided in the [custom_mesh_and_rule](https://github.com/AI-Hypercomputer/maxtext/tree/9e786c888cc7acdfc00a8f73064e285017e80b86/src/maxtext/configs/custom_mesh_and_rule) directory.

### v0.2.0

#### Changes

- New `tpu-post-train` target in PyPI. Please also use this installation option for running vllm_decode. See the [MaxText installation instructions](install_maxtext.md) for more info.
- [Qwen3-Next](https://github.com/AI-Hypercomputer/maxtext/blob/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/tests/end_to_end/tpu/qwen/next/run_qwen3_next.md) is now supported.
- New MaxText structure! MaxText has been restructured according to [RESTRUCTURE.md](https://github.com/AI-Hypercomputer/maxtext/blob/1b9e38aa0a19b6018feb3aed757406126b6953a1/RESTRUCTURE.md). Please feel free to share your thoughts and feedback.
- [Muon optimizer](https://kellerjordan.github.io/posts/muon) is now supported.
- DeepSeek V3.1 is now supported. Use existing configs for [DeepSeek V3 671B](https://github.com/AI-Hypercomputer/maxtext/blob/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/src/maxtext/configs/models/deepseek3-671b.yml) and load in V3.1 checkpoint to use model.
- [New RL and SFT Notebook tutorials](https://github.com/AI-Hypercomputer/maxtext/tree/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/src/maxtext/examples) are available.
- The [ReadTheDocs documentation site](index.md) has been reorganized.
- Multi-host support for GSPO and GRPO is now available via [new RL tutorials](tutorials/posttraining/rl_on_multi_host.md).
- A new guide, [What is Post Training in MaxText?](tutorials/post_training_index.md), is now available.
- Ironwood TPU co-designed AI stack announced. Read the [blog post on its co-design with MaxText](https://cloud.google.com/blog/products/compute/inside-the-ironwood-tpu-codesigned-ai-stack?e=48754805).
- [Optimized models tiering documentation](reference/models/tiering.md) has been refreshed.
- Added Versioning. Check out our [first set of release notes](release_notes.md)!
- Post-Training (SFT, RL) via [Tunix](https://github.com/google/tunix) is now available.
- Vocabulary tiling ([PR](https://github.com/AI-Hypercomputer/maxtext/pull/2242)) is now supported in MaxText! Adjust config `num_vocab_tiling` to unlock more efficient memory usage.
- The GPT-OSS family of models (20B, 120B) is now supported.

#### Deprecations

- Many MaxText modules have changed locations. Core commands like train, decode, sft, etc. will still work as expected temporarily. Please update your commands to the latest file locations
- install_maxtext_github_deps installation script replaced with install_maxtext_tpu_github_deps
- `tools/setup/setup_post_training_requirements.sh` for post training dependency installation is deprecated in favor of [pip installation](install_maxtext.md)

### v0.1.0

Our first MaxText PyPI package is here! MaxText is a high performance, highly scalable, open-source LLM library and reference implementation written in pure Python/JAX and targeting Google Cloud TPUs and GPUs for training. We are excited to make it easier than ever to get started.

Users can now install MaxText through pip, both for local development and through stable PyPI builds. Please see our [MaxText Installation Guide](install_maxtext.md) for more setup details.

Going forward, this page will document notable changes as we release new versions of MaxText.
