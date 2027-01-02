# Reference Parity When the Reference or the Model Doesn't Fit

## Symptom / When to Use
- The installed `transformers` release does not ship the model yet (`No module named 'transformers.models.<name>'`), so `generate_hf_golden_logits.py` / `--run_hf_model=true` cannot build a golden.
- Full-model FP32 weights exceed TPU HBM on the available slice (e.g. a 40B model in FP32 is ~160 GB / ~149 GiB vs 128 GiB on v4-8), so the FP32 `forward_pass_logit_checker` gate cannot run on TPU.
- BF16-vs-FP32 KL looks alarmingly high (max KL ≫ 0.1) and you need to decide whether it is a port bug or the model's own precision sensitivity.

## Action Ladder

### 1. Never trust a hand-written golden alone
A golden you transcribe from `modeling_<name>.py` shares any misreading with the MaxText port, so the two can agree while both are wrong. Before calling parity done, compare against the **official** modeling code at least once.

### 2. Run the official upstream modeling file without upgrading `transformers`
Copy `configuration_<name>.py` / `modeling_<name>.py` from `transformers@main` and load them as the real package path so their relative imports resolve:
```python
pkg = types.ModuleType("transformers.models.<name>"); pkg.__path__ = [SRC_DIR]
sys.modules["transformers.models.<name>"] = pkg
for name in ("configuration_<name>", "modeling_<name>"):
  spec = importlib.util.spec_from_file_location(f"transformers.models.<name>.{name}", f"{SRC_DIR}/{name}.py")
  mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
```
- Patch only API version skew (e.g. on an older 5.x wheel such as 5.16.1: add `modeling_utils.slice_logits_to_keep`, rename `cache=` → `past_key_values=` for `create_causal_mask` / `create_sliding_window_causal_mask` and the `MoeModelOutputWithPast` / `MoeCausalLMOutputWithPast` fields). Do not touch model math.
- Build the model on `meta`, fill it with **only key renames and expert stacking** from the safetensors (mirroring `transformers/conversion_mapping.py`), call `load_state_dict(strict=False, assign=True)`, and assert there are no missing or unexpected keys and no unused checkpoint tensors. Re-create non-persistent buffers (e.g. the rotary embedding) after the meta build.
- Save goldens in the `tests/assets/logits_generation/generate_hf_golden_logits.py` record format (`[{"prompt", "tokens", "logits"}]` as `.pkl`) so `forward_pass_logit_checker --golden_logits_path=...pkl` consumes them unchanged. Include a prompt longer than `sliding_window_size` and a chat-template prompt.

### 3. Run the full-model FP32 gate on the CPU backend
When FP32 weights do not fit in HBM, run the unchanged CLI with `JAX_PLATFORMS=cpu` and `hardware=cpu` (since `src/maxtext/configs/base.yml` defaults `hardware: 'tpu'`; `hardware=cpu` also bypasses TPU GMM kernels) on a high-RAM TPU VM host:
```bash
JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest python3 -m tests.utils.forward_pass_logit_checker \
  src/maxtext/configs/base.yml model_name=<name> load_parameters_path=<orbax>/0/items scan_layers=<true|false> \
  hardware=cpu weight_dtype=bfloat16 dtype=float32 activations_in_float32=true matmul_precision=highest \
  float32_logits=true float32_qk_product=true attention=dot_product sparse_matmul=True megablox=False use_tokamax_gmm=False \
  ici_fsdp_parallelism=1 per_device_batch_size=1 max_target_length=<L> max_prefill_predict_length=<L> \
  --golden_logits_path=<golden>.pkl --max_kl_div=0.1
```
- If the source checkpoint is BF16, `weight_dtype=bfloat16 dtype=float32` is numerically identical to FP32 weights for BF16-stored tensors (BF16→FP32 is exact; any FP32-stored source tensors such as strict-FP32 routers, biases, residual gates, or `softmax_offset`/sinks are truncated unless the layer pins `float32`) and roughly halves weight memory. `weight_dtype=float32` OOM-killed a 40B MoE at 280 GB RSS during Orbax restore on a 400 GB host; BF16 weights with FP32 compute peaked at 268 GB RSS and passed (Flint 1.1: max KL 5e-8 on 640 tokens).
- On TPU, also set `JAX_DEFAULT_MATMUL_PRECISION=highest` (and `use_tokamax_gmm=False` if a model YAML overrides `base.yml`'s `false` default): `jax_ragged_dot_gmm` in `src/maxtext/layers/moe.py` omits `precision=` when calling `jax.lax.ragged_dot`, so with `megablox=False use_tokamax_gmm=False` sparse MoE matmuls otherwise default to BF16 passes even with `matmul_precision=highest` (and unquantized `tokamax.ragged_dot` with `use_gmm_v2=False` hardcodes `jax.lax.Precision.DEFAULT`).
- Expect ~10 min per forward over a few thousand tokens for a 40B MoE on 240 host cores. Run checks one after another; two concurrent 100+ GB jobs will OOM-kill one of them.

### 4. Calibrate BF16 KL against the reference's own BF16 drift
Run the official reference in BF16 vs its own FP32 output on the same batch. If the reference drifts as much as MaxText (Flint 1.1: official HF BF16 max KL 22.0 vs MaxText 25.9, top-1 84.2% vs 84.1%), the model is precision-sensitive (e.g. top-k MoE expert flips amplified through large activations) and BF16-vs-FP32 max-KL gating is meaningless. Use the FP32 gate plus router replay (`forced_routed_experts`, a Python forward-call keyword argument rather than a CLI or config flag, via a small script or unit test for models in `FORCED_ROUTING_SUPPORTED_DECODER_BLOCKS` in `src/maxtext/configs/types.py`) to separate routing flips from math bugs.

## Guardrails & Cleanup
- Keep scratch goldens, overlay modeling files, and converted checkpoints out of the repository; record their paths in `{model_name}_handover.md`.
- If two FP32 implementations (e.g. hand-written vs official PyTorch, or MaxText vs PyTorch) disagree only on a few tokens and router replay brings them to ~1e-8 KL, the difference is a near-tie routing flip from summation order, not a bug.
