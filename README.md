<!--
 # Copyright 2023–2025 Google LLC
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

# MaxText

[![MaxText Tests](https://github.com/AI-Hypercomputer/maxtext/actions/workflows/ci_pipeline.yml/badge.svg?event=schedule)](https://github.com/AI-Hypercomputer/maxtext/actions/workflows/ci_pipeline.yml)
[![PyPI version](https://img.shields.io/pypi/v/maxtext)](https://pypi.org/project/maxtext/)

[**Documentation**](https://maxtext.readthedocs.io/en)
| [**Release Notes**](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/release_notes.md)

MaxText is a high performance, highly scalable, open-source LLM library and reference implementation written in pure Python/[JAX](https://docs.jax.dev/en/latest/jax-101.html) and targeting Google Cloud TPUs and GPUs for training.

MaxText provides a library of high performance models to choose from, including Gemma, Llama, DeepSeek, Qwen, and Mistral. For each of these models, MaxText supports pre-training (up to tens of thousands of chips) and scalable post-training, with popular techniques like Supervised Fine-Tuning (SFT) and Group Relative Policy Optimization (GRPO, a type of Reinforcement Learning) and Group Sequence Policy Optimization (GSPO, a type of Reinforcement Learning).

MaxText achieves high Model FLOPs Utilization (MFU) and tokens/second from single host to very large clusters while staying simple and largely "optimization-free" thanks to the power of JAX and the XLA compiler.

MaxText is the launching point for ambitious LLM projects both in research and production. We encourage you to start by experimenting with MaxText out of the box and then fork and modify MaxText to meet your needs.

Check out our [Read The Docs site](https://maxtext.readthedocs.io/en) or directly [Get Started](https://maxtext.readthedocs.io/page/getting_started.html) with your first MaxText run. If you’re interested in Diffusion models (Wan 2.1, Flux, etc), see the [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) repository in our AI Hypercomputer GitHub organization.

## Installation

See our installation guide to [install MaxText with pip from PyPI](https://maxtext.readthedocs.io/page/install_maxtext.html#from-pypi-recommended).

> **_NOTE:_** We recommend customers use the latest [PyPI release](https://pypi.org/project/maxtext/) (see [installation guide](docs/install_maxtext.md)) or corresponding [pre-built container images](docs/tutorials/build_maxtext.md#pre-built-maxtext-docker-images), while the `main` branch is not expected to be production-ready.
>
> We recommend running MaxText with Python 3.12, as it is our primary supported version. Other Python versions may encounter compatibility issues.

## Decoupled mode

See our guide on running MaxText in decoupled mode, without any GCP dependencies in [Decoupled Mode Guide](https://maxtext.readthedocs.io/page/run_maxtext/decoupled_mode.html).

<!-- NEWS START -->

## 🔥 Latest news 🔥

- [December 16, 2026] **Model deprecation notice:** 23 legacy model configs (GPT-3, Gemma 1/2, Llama 2/3, Mistral 7B, Mixtral 8x7B/8x22B, DeepSeek V2, and Qwen 2.5) have been moved to [`src/maxtext/configs/models/deprecated/`](https://github.com/AI-Hypercomputer/maxtext/tree/main/src/maxtext/configs/models/deprecated/). Passing `model_name=<model>` still works via automatic fallback with a `DeprecationWarning`. See the full list and recommended replacements in [Deprecated Model Configs](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/tiering.md#deprecated-model-configs).
- [December 11, 2026] Muse-Spark-Open-816B-A42B (text) is now supported. See the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/muse_spark/Run_Muse_Spark.md) for checkpoint conversion, pre-training, fine-tuning, and decoding details.
- [November 18, 2026] Kimi-K3 (2.8T total, 104B active) is now supported: a hybrid of Kimi Delta Attention (KDA) linear attention and MLA, with a latent MoE (896 experts), Attention Residuals, scanned layers, and an optional tokamax KDA kernel (`kda_kernel=tokamax`). Try the [kimi-k3](https://github.com/AI-Hypercomputer/maxtext/blob/main/src/maxtext/configs/models/kimi-k3.yml) config.
- [November 13, 2026] GLM-5.1 (744B) and GLM-5.2 (744B) with Cross-Layer IndexShare are now supported. See the [GLM-5.1 & GLM-5.2 model card](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/glm5.md) for checkpoint conversion, pre-training, unrolling, and decoding details.
- [November 19, 2026] Coming soon: **m3 (Modern MaxText Models)**, a simpler modeling stack where each model is self-contained and easy to read. See the [design doc](https://github.com/AI-Hypercomputer/maxtext/blob/48913f1809db2d095febff23556e2bdbb6faf7eb/src/maxtext/m3/DESIGN.md) for details.
- [November 17, 2026] MaxText now has an [agent skills library](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/README.md) of reusable workflows that AI coding assistants such as Codex, Claude Code, and GitHub Copilot can follow when working in MaxText:
  - [`model-bringup`](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/skills/model-bringup/SKILL.md) guides bringing a new Hugging Face LLM or VLM into MaxText, from porting its layers to JAX through checkpoint conversion, logit verification, and benchmarking, and its [troubleshooting wiki](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/skills/model-bringup/references/wiki/index.md) shows how to fit verification runs into limited TPU HBM.
  - [`maxtext-remat-estimator`](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/skills/maxtext-remat-estimator/SKILL.md) uses ahead-of-time compilation to find remat policies and per-device batch sizes that fit in HBM, without needing the target hardware.
  - [`maxtext-goodput`](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/skills/maxtext-goodput/SKILL.md) turns on Goodput measurement for a training job and shows where to read Goodput and Badput in logs and Google Cloud Monitoring.
  - [`maxtext-pr-upload`](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/skills/maxtext-pr-upload/SKILL.md) prepares MaxText pull requests and takes them through formatting, CI triage, stacked PRs, and code-owner review.
  - We also have shared coding and review guides in [`AGENTS.md`](https://github.com/AI-Hypercomputer/maxtext/blob/main/AGENTS.md) and `.agents/review/`: path-specific checks for [performance and sharding](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/performance.md), [TPU kernels](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/kernels.md), [m3 models and architecture](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/m3.md), [config and checkpoint compatibility](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/config-checkpoint.md), [GitHub workflows and CI](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/workflows.md), and [test quality and runtime](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/testing.md), alongside the [review protocol](https://github.com/AI-Hypercomputer/maxtext/blob/main/.agents/review/protocol.md). The Gemini PR review applies them automatically, and any coding assistant can use them to author and review MaxText changes.
- [October 23, 2026] DeepSeek V4 Pro (1600B) is now supported. See the [user guide](tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) for checkpoint conversion, pre-training, and evaluation details.
- [October 15, 2026] Qwen3.8 2.4T is now [supported](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/qwen/moe/run_qwen_moe.md).
- [October 8, 2026] MaxText now supports JEV-style decision scoring on TPU via vLLM; see the [Decision Models tutorial](https://maxtext.readthedocs.io/en/latest/tutorials/decision_models.html) for a Qwen3.5-9B example with Bespoke-Nimble LoRA weights.

- [August 19, 2026] Distributed low-communication training with **Streaming DiLoCo** is now supported in MaxText! Scale LLMs and MoEs across multi-slice TPU clusters and low-bandwidth DCN/WAN networks. See the [DiLoCo training tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html) and [DiLoCo theory reference](https://maxtext.readthedocs.io/en/maxtext-v0.2.5/reference/core_concepts/diloco.html) for details.
- [August 5, 2026] DeepSeek V4 Flash (284B) is now supported. See the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) for checkpoint conversion and evaluation details.
- [August 3, 2026] Tokamax GMM v2 is now available for MoE kernel. See the [MoE configuration guide](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/core_concepts/moe_configuration.md) for details on how to enable it.
- [July 15, 2026] RL is now supported for Qwen3 30B and GPT-OSS 20B. See the [Qwen3 30B RL tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.4/tutorials/posttraining/rl_qwen3_30b.html) and [GPT-OSS 20B RL tutorial](https://maxtext.readthedocs.io/en/maxtext-v0.2.4/tutorials/posttraining/rl_gptoss_20b.html) for details.
- [June 29, 2026] MaxText has migrated to [Flax NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html) from Linen. Existing workloads should continue running as normal. Please [let us know](https://github.com/AI-Hypercomputer/maxtext/issues/new?template=bug_report.yml) if you encounter any issues.

<details>
<summary><b>See more news</b></summary>

- [June 9, 2026] Qwen3.5 35B & 397B is now [supported](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/qwen/moe/run_qwen_moe.md).
- [May 29, 2026] A new eval framework is now available for running lm-eval, evalchemy, and custom benchmarks against MaxText checkpoints. See the [Evaluation guide](https://maxtext.readthedocs.io/en/maxtext-v0.2.3/guides/eval_framework.html) to get started.
- [May 6, 2026] Kimi-K2-Thinking, Kimi-K2.5 (text), and Kimi-K2.6 (text) are now supported. See [Run_Kimi.md](https://github.com/AI-Hypercomputer/maxtext/blob/main/tests/end_to_end/tpu/kimi/Run_Kimi.md#quantized-variants-k2-thinking-k25-k26) for details.
- [April 18, 2026] Added a new notebook [maxtext_with_gepa.ipynb](https://github.com/AI-Hypercomputer/maxtext/blob/3c7d8d27864fc12cccac07786f02bd0e5262c982/src/maxtext/examples/maxtext_with_gepa.ipynb) for optimizing AIME prompts using the GEPA framework with Maxtext.
- [April 14, 2026] Legacy `MaxText.*` post-training shims have been removed. Please refer to [src/MaxText/README.md](https://github.com/AI-Hypercomputer/maxtext/blob/0536605a8ca116087ed93178433a67e905be566c/src/MaxText/README.md) for details on the new command locations and how to migrate.
- [April 13, 2026] Kimi-K2 is now supported, along with MuonClip optimizer. Try the [kimi-k2-1t](https://github.com/AI-Hypercomputer/maxtext/blob/fa5b5ebf9a8e4f7a33bd88eae051dc21f3147791/src/maxtext/configs/models/kimi-k2-1t.yml) config and check the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/fa5b5ebf9a8e4f7a33bd88eae051dc21f3147791/tests/end_to_end/tpu/kimi/Run_Kimi.md).
- [April 10, 2026] [DeepSeek-V3.2](https://arxiv.org/pdf/2512.02556) is now supported, featuring DeepSeek Sparse Attention for long context. Try it out with the [deepseek3.2-671b](https://github.com/AI-Hypercomputer/maxtext/blob/20d93f62a91899dbbb8f23562973d75104411d3a/src/maxtext/configs/models/deepseek3.2-671b.yml) config. See the [user guide](https://github.com/AI-Hypercomputer/maxtext/blob/20d93f62a91899dbbb8f23562973d75104411d3a/tests/end_to_end/tpu/deepseek/Run_DeepSeek.md) for more details.
- [April 2, 2026] Gemma 4 multi-modal models (26B MoE, 31B dense) are now supported! Try them out with our [gemma4-26b](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/src/maxtext/configs/models/gemma4-26b.yml) and [gemma4-31b](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/src/maxtext/configs/models/gemma4-31b.yml) configs. For more details, see [Run_Gemma4.md](https://github.com/AI-Hypercomputer/maxtext/blob/cdc587f0935a5e2d6f8287b96669cf2e87a0acdc/tests/end_to_end/tpu/gemma4/Run_Gemma4.md).
- [March 6, 2026] New features from DeepSeek-AI are now supported: Conditional Memory via Scalable Lookup ([Engram](https://arxiv.org/abs/2601.07372)) and Manifold-Constrained Hyper-Connections ([mHC](https://arxiv.org/abs/2512.24880)). Try them out with our [deepseek-custom](https://github.com/AI-Hypercomputer/maxtext/blob/92f55e3d8123e225c2714a9bac40dd0a7f89efb0/src/maxtext/configs/models/deepseek-custom.yml) starter config.
- [March 5, 2026] New `tpu-post-train` [target in PyPI](https://pypi.org/project/maxtext). Please also use this installation option for running vllm_decode. See the [MaxText installation instructions](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/install_maxtext.html) for more info.
- [March 5, 2026] [Qwen3-Next](https://github.com/AI-Hypercomputer/maxtext/blob/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/tests/end_to_end/tpu/qwen/next/run_qwen3_next.md) is now supported.
- [February 27, 2026] New MaxText structure! MaxText has been restructured according to [RESTRUCTURE.md](https://github.com/AI-Hypercomputer/maxtext/blob/1b9e38aa0a19b6018feb3aed757406126b6953a1/RESTRUCTURE.md). Please feel free to share your thoughts and feedback.
- [December 22, 2025] [Muon optimizer](https://kellerjordan.github.io/posts/muon) is now supported.
- [December 10, 2025] DeepSeek V3.1 is now supported. Use existing configs for [DeepSeek V3 671B](https://github.com/AI-Hypercomputer/maxtext/blob/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/src/maxtext/configs/models/deepseek3-671b.yml) and load in V3.1 checkpoint to use model.
- [December 9, 2025] [New RL and SFT Notebook tutorials](https://github.com/AI-Hypercomputer/maxtext/tree/7656eb8d1c9eb0dd91e617a6fdf6ad805221221a/src/maxtext/examples) are available.
- [December 4, 2025] The [ReadTheDocs documentation site](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/index.html) has been reorganized.
- [December 3, 2025] Multi-host support for GSPO and GRPO is now available via [new RL tutorials](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/tutorials/posttraining/rl_on_multi_host.html).
- [November 20, 2025] A new guide, [What is Post Training in MaxText?](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/tutorials/post_training_index.html), is now available.
- [November 6, 2025] Ironwood TPU co-designed AI stack announced. Read the [blog post on its co-design with MaxText](https://cloud.google.com/blog/products/compute/inside-the-ironwood-tpu-codesigned-ai-stack?e=48754805).
- [October 29, 2025] [Optimized models tiering documentation](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/reference/models/tiering.html) has been refreshed.
- [October 12, 2025] Added Versioning. Check out our [first set of release notes](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/release_notes.html)!
- [October 10, 2025] Post-Training (SFT, RL) via [Tunix](https://github.com/google/tunix) is now available.
- [September 26, 2025] Vocabulary tiling ([PR](https://github.com/AI-Hypercomputer/maxtext/pull/2242)) is now supported in MaxText! Adjust config `num_vocab_tiling` to unlock more efficient memory usage.
- [September 24, 2025] The GPT-OSS family of models (20B, 120B) is now supported.
- [September 15, 2025] MaxText is now available as a [PyPI package](https://pypi.org/project/maxtext). Users can now [install maxtext through pip](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/install_maxtext.html).
- [September 5, 2025] MaxText has moved to an `src` layout as part of [RESTRUCTURE.md](https://github.com/AI-Hypercomputer/maxtext/blob/aca5b24931ebcbadb55a82e56ebffe8024874028/RESTRUCTURE.md). For existing environments, please run `pip install -e .` from MaxText root.
- [August 13, 2025] The Qwen3 2507 MoE family of models is now supported: MoEs: 235B Thinking & 480B Coder as well as existing dense models: 0.6B, 4B, 8B, 14B, and 32B.
- [July 27, 2025] Updated TFLOPS/s calculation ([PR](https://github.com/AI-Hypercomputer/maxtext/pull/1988)) to account for causal attention, dividing the attention flops in half. Accounted for sliding window and chunked attention reduced attention flops in [PR](https://github.com/AI-Hypercomputer/maxtext/pull/2009) and [PR](https://github.com/AI-Hypercomputer/maxtext/pull/2030). Changes impact large sequence configs, as explained in this [doc](https://maxtext.readthedocs.io/en/maxtext-v0.2.0/reference/performance_metrics.html)
- [July 16, 2025] We will be restructuring the MaxText repository for improved organization and clarity. Please review the [proposed structure](https://github.com/AI-Hypercomputer/maxtext/blob/aca5b24931ebcbadb55a82e56ebffe8024874028/RESTRUCTURE.md) and provide feedback.
- [July 11, 2025] Multi-Token Prediction (MTP) training support! Adds an auxiliary loss based on predicting multiple future tokens, inspired by [DeepSeek-V3 paper](https://arxiv.org/html/2412.19437v1), to enhance training efficiency.
- [June 25, 2025] DeepSeek R1-0528 variant is now supported.
- [April 24, 2025] Llama 4 Maverick models are now supported.

</details>
<!-- NEWS END -->

## Use cases

MaxText provides a library of models and demonstrates how to perform pre-training or post-training with high performance and scale.

MaxText leverages [JAX AI libraries](https://docs.cloud.google.com/tpu/docs/jax-ai-stack) and presents a cohesive and comprehensive demonstration of training at scale by using [Flax](https://flax.readthedocs.io/en/latest/) (neural networks), [Tunix](https://github.com/google/tunix) (post-training), [Orbax](https://orbax.readthedocs.io/en/latest/) (checkpointing), [Optax](https://optax.readthedocs.io/en/latest/) (optimization), and [Grain](https://google-grain.readthedocs.io/en/latest/) (dataloading).

In addition to pure text-based LLMs, we also support multi-modal training with Gemma 3, Gemma 4, and Llama 4 VLMs.

### Pre-training

If you’re building models from scratch, MaxText can serve as a reference implementation for experimentation, ideation, and inspiration - just fork and modify MaxText to train your model, whether it’s a small dense model like Llama 8B, or a large MoE like DeepSeek-V3. Experiment with configs and model design to build the most efficient model on TPU or GPU.

MaxText provides opinionated implementations for how to achieve optimal performance across a wide variety of dimensions like sharding, quantization, and checkpointing.

### Post-training

If you are post-training a model, whether it is proprietary or open source, MaxText provides a scalable framework using Tunix. For RL (like GRPO), we leverage vLLM for sampling and Pathways (soon) for multi-host.

Our goal is to provide a variety of models (dimension “a”) and techniques (dimension “b”), so you can easily explore (a) * (b) combinations and efficiently train the perfect model for your use case.

Check out these getting started guides:

- Supervised Fine Tuning (SFT)
  - [SFT on Single-Host TPUs](https://maxtext.readthedocs.io/page/tutorials/posttraining/sft.html)
  - [SFT on Multi-Host TPUs](https://maxtext.readthedocs.io/page/tutorials/posttraining/sft_on_multi_host.html)
- Reinforcement Learning (RL)
  - [RL on Single-Host TPUs](https://maxtext.readthedocs.io/page/tutorials/posttraining/rl.html)
  - [RL on Multi-Host TPUs](https://maxtext.readthedocs.io/page/tutorials/posttraining/rl_on_multi_host.html)

### Model library

MaxText aims to provide you with the best OSS models, whether as a reference implementation, or to post-train and then serve with vLLM.

**Supported JAX models in MaxText**

- Google
  - Gemma 4 (26B MoE, 31B Dense)
  - Gemma 3 (4B, 12B, 27B)
  - Gemma 2 (2B, 9B, 27B) *(deprecated)*
  - Gemma 1 (2B, 7B) *(deprecated)*
- Alibaba
  - Qwen 3.8 MoE (2.4T)
  - Qwen 3.5 MoE (35B, 397B)
  - Qwen 3 Next (80B)
  - Qwen 3 MoE (30B, 235B), Qwen 3 MoE 2507 (235B, 480B)
  - Qwen 3 Dense (0.6B, 1.7B, 4B, 8B, 14B, 32B)
  - Qwen 2.5 (1.5B, 7B, 14B) *(deprecated)*
- DeepSeek AI
  - DeepSeek V4 (284B Flash, 1600B Pro)
  - DeepSeek V3.2 (671B)
  - DeepSeek V3.1 (671B)
  - DeepSeek V3 0324 (671B), DeepSeek R1 0528 (671B)
  - DeepSeek V2 (16B, 236B) *(deprecated)*
- Moonshot AI
  - Kimi K3 (2.8T)
  - Kimi K2 (1T), Kimi K2-Thinking (1T)
  - Kimi K2.5 (text), Kimi K2.6 (text)
- Z.ai (Zhipu AI)
  - GLM-5.1 (744B), GLM-5.2 (744B)
- Meta
  - Muse Spark Open (816B-A42B, text)
  - Llama 4 Scout (109B) & Maverick (400B)
  - Llama 3.3 (70B), 3.1 (8B, 70B, 405B), 3.0 (8B, 70B, 405B, *deprecated*)
  - Llama 2 (7B, 13B, 70B) *(deprecated)*
- OpenAI
  - GPT-OSS (20B, 120B)
  - GPT3 (52K, 6B, 22B, 175B) *(deprecated)*
- Mistral AI
  - Mixtral (8x7B, 8x22B) *(deprecated)*
  - Mistral (7B) *(deprecated)*
- Diffusion Models
  - See [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion) (LTXV, Wan 2.1, Flux, SDXL, etc)

> **Note:** Models marked *deprecated* have had their configs moved to [`src/maxtext/configs/models/deprecated/`](https://github.com/AI-Hypercomputer/maxtext/tree/main/src/maxtext/configs/models/deprecated/) (still resolved automatically with a `DeprecationWarning`). See [Deprecated Model Configs](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/tiering.md#deprecated-model-configs) for recommended replacements.

## Get involved

Please join our [Discord Channel](https://discord.com/invite/2H9PhvTcDU) and if you have feedback, you can file a feature request, documentation request, or bug report [here](https://github.com/AI-Hypercomputer/maxtext/issues/new/choose).

## License

[Apache License 2.0](LICENSE)
