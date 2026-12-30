(supported-models)=

# Supported models list

> **Purpose**: This page provides detailed, reference-style information about model families supported in MaxText. This page is a technical dictionary for quick lookup, reproducibility, and customization.

## Overview

MaxText is an open-source, high-performance LLM framework written in Python/JAX. It targets Google Cloud TPUs and NVIDIA GPUs for training. MaxText prioritizes scalability (from a single host to recent runs with tens of thousands of chips), high Model FLOPs Utilization (MFU), and simplicity by leveraging JAX with the XLA compiler and optimized JAX Pallas kernels.

**Key capabilities and features**:

- **Supported Precisions**: FP32, BF16, INT8, and FP8.
- **Ahead-of-Time Compilation (AOT)**: For faster model development/prototyping and earlier OOM detection.
- **Quantization**: Via **Qwix** (recommended) and AQT (deprecated). See the [Quantization guide](../core_concepts/quantization.md).
- **Diagnostics**: Simple logging via `max_logging`, profiling in **XProf**, and visualization in **TensorBoard**.
- **Multi-Token Prediction (MTP)**: Enables token efficient training with multi-token prediction.
- **Elastic Training**: Fault-tolerant and dynamic scale-up/scale-down on Cloud TPUs with Pathways.
- **Flexible Remat Policy**: Provides fine-grained control over memory-compute trade-offs. Users can select pre-defined policies (like 'full' or 'minimal') or set the policy to **'custom'**.

(supported-model-families)=

## Supported model families

> _**Note on GPU Coverage**: Support and tested configurations for NVIDIA GPUs can vary by model family. Please see the specific model guides for details._

**Primary Platforms**: All model families listed below target **TPU** and **NVIDIA GPUs**.

### Llama

- **Variants**: Llama 2; **Llama 3 / 3.1 / 3.3**; Llama 4 (**Scout**, **Maverick**; text & multimodal)
- **Notes**: RoPE, RMSNorm, SwiGLU; GQA; routed experts (Llama 4); **QK-Norm** (Llama 4); multimodal projector & vision encoder.

### Mistral / Mixtral

- **Variants**: Mistral (dense); Mixtral 8×7B, 8×22B (MoE)
- **Notes**: Sliding-Window Attention (SWA), GQA; MoE top-k with load-balancing loss.

### Gemma

- **Variants**: Gemma 1 (2B/7B), Gemma 2 (2B/9B/27B), Gemma 3 (4B/12B/27B), **Gemma 4 (31B Dense, MoE 26B-A4B)** (text & multimodal)
- **Notes**: RMSNorm; RoPE; GELU/SwiGLU; **QK-Norm** (Gemma 3, 4); **Value Norm** (Gemma 4); Interleaved sliding-window & global attention (Gemma 3, 4); routed + shared experts (Gemma 4); long-context scaling.

### DeepSeek

- **Variants**: V2 (16B, 236B), V3 (671B) / R1 / V3.1, V3.2 (671B), V4 Flash (284B), V4 Pro (1600B), **V4.1 Flash (749B)** (text & multimodal)
- **Notes**: MLA; shared/finer-grained experts; MTP; YaRN-style scaling; DeepSeek Sparse Attention (V3.2); Heavily compressed attention + compressed sparse attention + manifold-constrained hyperconnections + HashRouting (V4); sliding-window and compressed sparse hybrid attention + Engram conditional N-gram memory + 32-layer ViT/aligner vision tower + FP8/FP4 block-scaled checkpoint loading (V4.1 Flash).

### Qwen3

- **Variants**: Dense (0.6B–32B); MoE (30B-A3B, 235B-A22B, 480B Coder), MoE with Hybrid Attention (Next-80B-A3B)
- **Notes**: **QK-Norm**, GQA, SwiGLU, RMSNorm, RoPE, GatedDeltaNet.

### Qwen3.5

- **Variants** MoE with Hybrid Attention (35B-A3B, 397B-A17B)
- **Notes**: GatedDeltaNet, GQA, Multimodal, MoE.

### Qwen3.8

- **Variants**: MoE with Hybrid Attention (2.4T-A95B)
- **Notes**: GatedDeltaNet, GQA, MoE.

### GPT-OSS

- **Variants**: 20B, 120B
- **Notes**: Local–Global interleaved attention, GQA, attention sink; YaRN-style scaling; MoE.

### Kimi

- **Variants**: K2 (1T), K2-Thinking (1T), K2.5 (text), K2.6 (text)
- **Notes**: DeepSeek V3 architecture; MuonClip optimizer

### GLM

- **Variants**: GLM-5.1 (`glm5.1-744b`, 744B), GLM-5.2 (`glm5.2-744b`, 744B)
- **Notes**: 78 layers (3 dense + 75 MoE with 256 routed + 1 shared expert, top-8 sigmoid routing with loss-free `MoEBiasVar`); Multi-Head Latent Attention (MLA) with Dynamic Sparse Attention (DSA) Lightning Indexer; Cross-Layer IndexShare (`use_index_share`, `index_share_pattern`, `prune_shared_indexers` in GLM-5.2); interleaved RoPE up to 202K (GLM-5.1) and 1M (GLM-5.2) context.

### Muir

- **Variants**: Muir-1.3B (`muir-1.3b`, 1.34B)
- **Notes**: Channel-wise gated delta-rule linear attention with fused sensitivity-allocated low-rank gating (`(64, 64, 128, 128, 128)`), matched-filter query readout, causal depthwise short convolution, contractive symmetrized erasure, and VMEM-fused Pallas/Mosaic TPU kernels via Tokamax (`tokamax.ops.experimental.muir_attention`).

### Flint

- **Variants**: Flint (`flint-40b`, alias for `RecursiveSI/flint`, 39.8B total / ~2.5B active), Flint 1.1 (`flint-v1.1`, `RecursiveSI/flint-v1.1`, identical architecture)
- **Notes**: 49 layers (2 dense Full+NoPE prefix + 11×4 scanned MoE cycles `[SWA+RoPE, SWA+RoPE, SWA+RoPE, Full+NoPE]` + 3-layer MoE tail `[SWA+RoPE, SWA+RoPE, Full+NoPE]`); 32Q/4KV GQA with per-head QK RMSNorm and learned attention sinks (`softmax_offset`), `sliding_window_size=513`; 256 routed experts (top-6 sigmoid with renorm) + always-active ungated shared expert.

## Parallelism building blocks

MaxText supports a wide range of parallelism strategies for scaling training and inference across TPUs and GPUs:

- **FSDP (Fully Sharded Data Parallel)**: Reduces memory footprint by sharding parameters and optimizer states across devices.
- **TP (Tensor Parallelism)**: Splits tensor computations (e.g., matrix multiplications, attention heads) across devices for intra-layer speedups.
- **EP (Expert Parallelism)**: Distributes MoE experts across devices, supporting dropless routing and load balancing to ensure efficient utilization.
- **DP (Data Parallelism)**: Replicates the model across devices while splitting the input data batches.
- **PP (Pipeline Parallelism)**: Splits layers across device stages to support extremely large models by managing inter-stage communication.
- **CP (Context Parallelism)**: Splits sequence tokens across devices, complementing tensor parallelism for long-context workloads.
- **Hybrid Parallelism**: Allows for flexible combinations of FSDP, TP, EP, DP, PP, and CP to maximize hardware utilization based on model size and topology.

## Performance characteristics

The following summarizes observed runtime efficiency and scaling behaviors of MaxText across different hardware and model types, based on published benchmarks and large-scale runs.

- **High MFU**: MaxText targets high Model FLOPs Utilization across scales; exact numbers vary by model, hardware and config. See [**Performance Metrics → MFU**](../performance_metrics.md#performance-metrics) for the definition and how we calculate it.
- **Quantization**: MaxText supports quantization via both the Qwix and AQT (deprecated) libraries. Qwix is the recommended approach, providing a non-intrusive way to apply various quantization techniques, including Quantization-Aware Training (QAT) and Post-Training Quantization (PTQ).
- **MoE**: The Mixture-of-Experts implementation features dropless routing with efficient kernels including Megablox, `jax.lax.ragged_dot`, and Tokamax Ragged Dot.
- **Multi-Token Prediction (MTP)**: This feature improves training efficiency on DeepSeek-style models by adding an auxiliary loss based on predicting multiple future tokens.
- **Long-Context Optimizations**: Implements various efficient attention mechanisms, including: Grouped-Query Attention (GQA), Sliding-Window Attention (SWA), Local–Global interleaved attention, Multi-Head Latent Attention (MLA). They reduce the KV-cache size, making it possible to handle long contexts efficiently.

## References

- [MaxText Repo](https://github.com/AI-Hypercomputer/maxtext)

- **Model Implementation Guides & Source Code:**

  - **Llama**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/llama2/run_llama2.md) | [Llama2 and Llama3 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/llama2.py) | [Llama4 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/llama4.py)
  - **Gemma**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/gemma/Run_Gemma.md) | [Gemma Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/gemma.py) | [Gemma2 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/gemma2.py) | [Gemma3 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/gemma3.py) | [Gemma4 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/gemma4.py)
  - **Mixtral**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/mixtral/Run_Mixtral.md) | [Mixtral Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/mixtral.py) | [Mistral Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/mistral.py)
  - **DeepSeek**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) | [DeepSeek Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/deepseek.py) | [DeepSeek4 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/deepseek4.py) | [DeepSeek4.1 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/deepseek41.py) | [DeepSeek4.1 Vision Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/deepseek41_vision.py)
  - **Qwen**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/qwen/moe/run_qwen_moe.md) |
    [Qwen3-Next Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/qwen/next/run_qwen3_next.md) |
    [Qwen3 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/qwen3.py) | [Qwen3-Next Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/qwen3.py) |
    [Qwen3.5 & Qwen3.8 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/qwen3_5.py)
  - **GPT-OSS**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/gpt_oss/run_gpt_oss.md) | [GPT-OSS Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/gpt_oss.py)
  - **Kimi**: [Guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/kimi/Run_Kimi.md) | [K2 reuses DeepSeek Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/deepseek.py)
  - **GLM**: [Model Card](glm5.md) | [GLM5 Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/glm5.py) | [E2E Conversion Script](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/glm5/glm5.2-744b/1_test_glm5.sh) | [E2E TPU Script](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/glm5/glm5.2-744b/2_test_glm5.sh)
  - **Muir**: [Model Card](muir.md) | [Muir Layer](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/layers/attention_muir.py) | [Muir Decoder](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/muir.py) | [Muir-1.3B Config](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/muir-1.3b.yml)
  - **Flint**: [Flint Source](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/models/flint.py) | [Flint 1.1 Config](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/flint-v1.1.yml) | [Flint 40B Config](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/flint-40b.yml)

- **Technical Explanations:**

  - [Parallelism & Sharding](../../guides/optimization/sharding.md)
  - [Quantization Documentation](../core_concepts/quantization.md)
  - [AOT Compilation Instructions](../../guides/monitoring_and_debugging/features_and_diagnostics.md#ahead-of-time-compilation-aot)
