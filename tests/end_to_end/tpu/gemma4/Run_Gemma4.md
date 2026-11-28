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

# Gemma4

Gemma is a family of open models built by Google DeepMind. [Gemma 4](https://ai.google.dev/gemma) models are multimodal, handling text and image input and generating text output. This release includes open-weights models in both pre-trained and instruction-tuned variants, featuring a context window of up to 256K tokens and multilingual support in over 140 languages.

Gemma 4 in MaxText is available in four sizes — two small variants (E2B, E4B) and the larger Dense (31B) / Mixture-of-Experts (MoE) (26B A4B) configurations — and is well-suited for tasks like text generation, coding, and reasoning. The models are designed for enhanced performance and efficiency, capable of running on environments ranging from laptops and servers.

We provide examples for checkpoint conversion scripts at [tests/end_to_end/tpu/gemma4](https://github.com/AI-Hypercomputer/maxtext/tree/main/tests/end_to_end/tpu/gemma4).

## E2B / E4B small variants

E2B and E4B are the **edge-device** ("E") variants — both **dense** (no MoE) — built for on-device deployment. The configs at `src/maxtext/configs/models/gemma4-e2b.yml` and `src/maxtext/configs/models/gemma4-e4b.yml` introduce two architecture features beyond the dense Gemma 4 path:

- **Per-Layer Embedding (PLE).** Each decoder layer consumes a per-layer slice of an extra embedding tensor injected by `Gemma4SmallPLE`. Controlled by `hidden_size_per_layer_input` and `vocab_size_per_layer_input`.
- **KV sharing.** The last `num_kv_shared_layers` layers reuse the K / V projections from the most recent non-shared layer of the same attention type (sliding↔sliding, full↔full). E2B additionally widens the MLP on shared layers (`use_double_wide_mlp: true`).

Both features are tied to per-layer state that is not expressible inside `nn.scan`, so E2B / E4B require `scan_layers=false`. Image inputs are enabled with `use_multimodal=true`, as for the larger variants.

## Pre-training
You can train from scratch to generate a new checkpoint. One example command to run pretraining Gemma4-26B model is as follows:

```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml model_name=gemma4-26b base_output_directory=${BASE_OUTPUT_DIRECTORY?} dataset_type=grain grain_file_type=tfrecord dataset_path=${DATASET_PATH?} tokenizer_path=google/gemma-4-26b-a4b-it per_device_batch_size=1 run_name=runner_pretrain_gemma4_26b steps=10 enable_checkpointing=false sharding_tolerance=0.03
```

### Load balance loss (MoE only)
Gemma4-26B is a Mixture-of-Experts model and uses an auxiliary load balance loss during training to encourage uniform expert utilization. The weight is controlled by `load_balance_loss_weight` and defaults to `0.001` in `src/maxtext/configs/models/gemma4-26b.yml`. To tune or disable it, override from the command line, for example:

```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml model_name=gemma4-26b <other flags> load_balance_loss_weight=0.01
```

Set `load_balance_loss_weight=0.0` to turn the auxiliary loss off. This flag has no effect on the dense Gemma4-31B model.

## Checkpoint Conversion
To obtain the Gemma4 model weights, you can access them on Hugging Face (e.g., [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)). You will need to accept the Gemma4 license through your Hugging Face account and provide your Hugging Face access token (as `HF_TOKEN`) for authentication. You can then convert them directly into a MaxText compatible format. Here's an example of converting the model weights using the conversion script (`tests/end_to_end/tpu/gemma4/26b/convert_gemma4.sh`):

```sh
python3 -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml \
    model_name=gemma4-26b \
    hf_access_token=${HF_TOKEN} \
    base_output_directory=${MODEL_BUCKET}/26b/converted/${idx} \
    use_multimodal=true \
    scan_layers=false \
    --lazy_load_tensors=False
```

This will convert the checkpoints and save them to a Google Cloud Storage (GCS) bucket.

### E2B / E4B conversion (text-only)

The scripts below convert the small variants without the vision tower (`use_multimodal=false`); `tests/end_to_end/tpu/gemma4/e2b/test_gemma4_multimodal.sh` converts E2B with it and checks the logits for an image. Conversion scripts live at `tests/end_to_end/tpu/gemma4/e2b/convert_gemma4.sh` (instruction-tuned) and `tests/end_to_end/tpu/gemma4/e2b/convert_gemma4_base.sh` (pre-trained base), and the same pair under `tests/end_to_end/tpu/gemma4/e4b/`. They follow the same shape as the larger Gemma 4 scripts. Example:

```sh
python3 -m maxtext.checkpoint_conversion.to_maxtext src/maxtext/configs/base.yml \
    model_name=gemma4-e2b \
    hf_access_token=${HF_TOKEN} \
    --hf_model_path=${HF_MODEL} \
    base_output_directory=${MODEL_BUCKET}/e2b/converted/${idx} \
    use_multimodal=false \
    scan_layers=false
```

Each `convert_gemma4.sh` script ends with a `forward_pass_logit_checker` run that loads the just-saved MaxText checkpoint and the original HF model on the fly and asserts that the two produce equivalent logits (`--max_kl_div=0.03`). The round-trip is the recommended smoke test after touching the model code, the param map, or either YAML.

## Fine-tuning
After the conversion, you will have a MaxText compatible checkpoint which allows you to fine-tune it with different datasets. For more comprehensive guides, please refer to our tutorials on [Multimodal Supervised Fine-Tuning](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/tutorials/posttraining/multimodal.md#supervised-fine-tuning) and [Supervised Fine-Tuning](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/tutorials/posttraining/sft.md). One example command to fine-tune a Gemma4-26B model is as follows:

```sh
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml model_name=gemma4-26b base_output_directory=${BASE_OUTPUT_DIRECTORY?} dataset_type=synthetic tokenizer_type=huggingface load_parameters_path=${CONVERTED_CHECKPOINT?} tokenizer_path=google/gemma-4-26b-a4b-it per_device_batch_size=1 run_name=runner_finetune_gemma4_26b steps=10 enable_checkpointing=true sharding_tolerance=0.03
```

## Inference

Run Gemma 4 inference on vLLM using the MaxText model implementation, via the
[out-of-tree](https://github.com/vllm-project/tpu-inference/blob/main/docs/getting_started/out-of-tree.md)
vLLM model plugin. Weights are loaded directly from a MaxText (Orbax) checkpoint. See the general
[Inference Tutorial](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/tutorials/inference.md)
for installation and online/RL workflows; this guide is the Gemma 4 quickstart.

### Installation

Install MaxText with the `tpu-post-train` extra (it provides the vLLM adapter plugin and the pinned `tpu-inference` / `vllm` versions), then verify the plugin is present:

```sh
pip show maxtext_vllm_adapter
```

If it is missing, run:

```sh
install_tpu_post_train_extra_deps
```

### Offline inference

`maxtext.inference.vllm_decode` runs offline decode through vLLM (it sets `NEW_MODEL_DESIGN=1` for you; you only set it yourself for direct `vllm serve`). Set `HF_HUB_OFFLINE=1` if the tokenizer is already cached locally. Pass `src/maxtext/configs/base.yml` as the config — the vLLM adapter applies `src/maxtext/configs/inference/vllm.yml` internally for the model. The vLLM path requires an **unscanned** checkpoint, so pass `scan_layers=False` (as the examples below do).

Dense models (e.g. `gemma4-31b`):

```sh
python3 -m maxtext.inference.vllm_decode src/maxtext/configs/base.yml \
    model_name=gemma4-31b \
    tokenizer_path=google/gemma-4-31b-it \
    load_parameters_path=${CONVERTED_CHECKPOINT} \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    ici_tensor_parallelism=4 scan_layers=False \
    prompt="Who was Albert Einstein?" use_chat_template=True
```

MoE models (e.g. `gemma4-26b`) additionally require `prefuse_moe_weights=True`, which pre-fuses
the expert gate/up projections into the per-shard layout the fused-MoE kernel expects — required
for correct output with `ici_tensor_parallelism` > 1:

```sh
python3 -m maxtext.inference.vllm_decode src/maxtext/configs/base.yml \
    model_name=gemma4-26b \
    tokenizer_path=google/gemma-4-26b-a4b-it \
    load_parameters_path=${CONVERTED_CHECKPOINT} \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    ici_tensor_parallelism=4 scan_layers=False prefuse_moe_weights=True \
    prompt="Who was Albert Einstein?" use_chat_template=True
```

Set `model_name`/`tokenizer_path` to your variant (`gemma4-26b`, `gemma4-31b`) and
`ici_tensor_parallelism` to the number of chips — pass an explicit count (e.g. `4` on a v5p-8), not
`-1`, since `vllm_decode` forwards this value directly to vLLM's `tensor_parallel_size`.

#### E2B / E4B

`gemma4-e2b` and `gemma4-e4b` run through the same `vllm_decode` entry point as the larger variants, but the `-it` fine-tunes need **three things** the larger models tolerate without:

1. **A system prompt** ([per the HF model card](https://huggingface.co/google/gemma-4-E2B-it)) — without it the `-it` checkpoints drift off-topic at any temperature.
2. **Stochastic sampling** `temperature=1.0, top_p=0.95, top_k=64` (the model card's recommended settings). Greedy decoding tends to loop on these small checkpoints, independent of the MaxText path.
3. **The full stop-token set.** The upstream `google/gemma-4-*-it` repos declare `eos_token_id: [1, 106, 50]` (`<eos>`, `<turn|>`, `<|tool_response>`). If a converted checkpoint only carries `eos_token_id: 1`, end-of-turn `<turn|>` is no longer registered as a stop and generation runs to `max_tokens`. Using the upstream repo id for `tokenizer_path` keeps the full stop list automatically. A local checkpoint dir works equally well — just verify its `generation_config.json` carries the full list.

The CLI form, using the `system_prompt=` flag and the model card's sampling params:

```sh
python3 -m maxtext.inference.vllm_decode src/maxtext/configs/base.yml \
    model_name=gemma4-e2b \
    tokenizer_path=google/gemma-4-e2b-it \
    load_parameters_path=${CONVERTED_CHECKPOINT} \
    vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
    ici_tensor_parallelism=1 scan_layers=False \
    system_prompt="You are a helpful assistant." \
    prompt="Who was Albert Einstein?" use_chat_template=True \
    decode_sampling_temperature=1.0 \
    decode_sampling_nucleus_p=0.95 \
    decode_sampling_top_k=64
```

Or via the Python API, useful for fixing a seed or stitching multiple requests:

```python
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
adapter.register()
from vllm import LLM
from vllm.sampling_params import SamplingParams
import transformers

llm = LLM(
    model="google/gemma-4-e2b-it",                     # tokenizer + HF config dir
    hf_overrides={"architectures": ["MaxTextForCausalLM"]},
    additional_config={
        "maxtext_config": {
            "model_name": "gemma4-e2b",                # or gemma4-e4b
            "scan_layers": False,
            "load_parameters_path": "${CONVERTED_CHECKPOINT}",
        }
    },
    tensor_parallel_size=1,                            # set to chip count (e.g. 4 on v5p-8)
    max_model_len=1024,
)

tok = transformers.AutoTokenizer.from_pretrained("google/gemma-4-e2b-it")
prompt = tok.apply_chat_template(
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Who was Albert Einstein?"},
    ],
    tokenize=False,
    add_generation_prompt=True,
)

out = llm.generate(
    [prompt],
    SamplingParams(temperature=1.0, top_p=0.95, top_k=64,
                   seed=42, max_tokens=300),
)
print(out[0].outputs[0].text)
```
