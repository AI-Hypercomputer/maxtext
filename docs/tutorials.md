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

# Tutorials

Explore our tutorials to learn how to use MaxText, from your first run to advanced post-training techniques.

````{grid} 1 2 2 2
---
gutter: 2
---
```{grid-item-card} 🛠️ Build and upload MaxText Docker Images
---
link: tutorials/build_maxtext
link-type: doc
---
Step-by-step guide for building MaxText docker images.
```

```{grid-item-card} 📚 Pre-training
:link: tutorials/pretraining
:link-type: doc

Step-by-step guides for pre-training with real datasets like C4 using HuggingFace, Grain, or TFDS.
```

```{grid-item-card} 🌐 DiLoCo Training
:link: tutorials/diloco_pretraining
:link-type: doc

Step-by-step production recipes for distributed low-communication multi-slice training with DiLoCo and Streaming DiLoCo.
```

```{grid-item-card} 🧩 Post-training
:link: tutorials/post_training_index
:link-type: doc

Techniques for SFT, RL, and other post-training workflows on TPU.
```

```{grid-item-card} 📊 Inference
:link: tutorials/inference
:link-type: doc

Step-by-step guides for running inference of MaxText models on vLLM.
```

```{grid-item-card} 📋 Decision Models
:link: tutorials/decision_models
:link-type: doc

Score allowed answers with MaxText on vLLM, including a Qwen3.5-9B example with LoRA weights.
```

```{grid-item-card} 🎬 Diffusion Models (Experimental)
:link: tutorials/diffusion
:link-type: doc

Convert, sample, and pre-train video diffusion models (Wan 2.1 / 2.2) using MaxText's experimental M3 layout on single-host TPU VMs and multi-host GKE clusters.
```
````

```{toctree}
---
hidden:
maxdepth: 1
---
tutorials/build_maxtext.md
tutorials/pretraining.md
tutorials/diloco_pretraining.md
tutorials/post_training_index.md
tutorials/inference.md
tutorials/decision_models.md
tutorials/diffusion.md
```
