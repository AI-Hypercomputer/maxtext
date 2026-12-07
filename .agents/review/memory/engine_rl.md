# Review Memory: Training Engine, Post-Training (SFT/RL/Tunix), & vLLM

<!-- Auto-selected by path for MaxText PR reviews. Keep platform-neutral and OSS-safe. -->

**Scope:** Applies to `training_engine/`, `trainers/`, and `integration/`.

-   **Strip Static Payload Metadata & Pass `GraphDef` Explicitly to JIT Kernels
    (PR #5219)**: In `training_engine/maxtext_engine.py`, strip
    `RLTrainerPayload.metadata` via `dataclasses.replace(payload, metadata={})`
    in `_prepare_batch` and `fwd_only` so varying per-microbatch static metadata
    does not cause XLA recompiles, and pass `graphdef` explicitly (with
    `in_shardings[0]=None`) into jitted kernels like `fwd_only` rather than
    closing over `self._model_graphdef`.
-   **Never Queue Donated State in `InflightThrottler` & Settle Host-Offloaded
    Optimizer State (PR #5088)**: In `training_engine/maxtext_engine.py`, pass
    lightweight non-donated outputs like `grad_norm` (never donated
    `state_pure`, which raises `'Array has been deleted'` and pins parameter
    trees) to `self._throttler.add_computation`, rate-limit `eval_step` with
    `wait_for_next()` / `add_computation(...)` (PR #5097), and call
    `_settle_state(shard_zero1=...)` with `_with_optimizer_on_device` on eager
    paths when `optimizer_memory_host_offload` is enabled.
-   **Override `PeftTrainer.eval_loss_fn` with `is_train=False` for SFT Eval
    (PR #5485)**: Because Tunix's `PeftTrainer.with_loss_fn()` assigns the same
    callable to both `loss_fn` and `eval_loss_fn`, SFT setup in
    `trainers/post_train/sft/train_sft.py` (`use_maxtext_loss_function`) must
    explicitly set `trainer.eval_loss_fn = make_loss_func(is_train=False)` so
    evaluation disables dropout, omits MTP auxiliary loss, and skips sparsity
    `batch_stats` updates.
-   **Reject Unsupported Auxiliary Loss Flags When an Objective Only Supports
    Plain CE (PR #4891)**: When integrating a new objective that implements only
    weighted cross-entropy (`training_objective == "block_diffusion"` in
    `train_sft.py`), explicitly raise `ValueError` in `validate_config` for
    nonzero `z_loss_multiplier`, `load_balance_loss_weight`, `mtp_num_layers`,
    or `indexer_loss_scaling_factor`.
-   **Only Treat `StopTraining` Caused by `StopIteration` as Data Exhaustion in
    `BaseDataHooks` (PR #5618)**: In `trainers/post_train/hooks.py`
    (`BaseDataHooks.load_next_train_batch`), return `None` on
    `exceptions.StopTraining` only when
    `isinstance(e.__cause__ or e.__context__, StopIteration)`; re-raise all
    other exceptions so data-loading failures do not silently exit training with
    code `0`.
-   **Use Atomic Regex Groups for RL Reward Parsing & Propagate `distill_beta`
    to Teacher (PR #6082, PR #5580)**: Use atomic groups `(?>.*?...)` in
    `trainers/post_train/rl/utils_rl.py` (`get_match_format_regex`) so
    completions repeating unclosed tag literals cannot trigger catastrophic
    backtracking, and in `train_distill.py` propagate `distill_beta` via
    `teacher_overrides.setdefault`.
-   **Align `cache_heads` and `paged_kv_heads` Logical Axis Order with
    `activation_kv_heads` (PR #5111)**: In `configs/inference/vllm.yml` and
    custom `logical_axis_rules`, verify that `cache_heads` and `paged_kv_heads`
    map physical axes in the same order as `activation_kv_heads`
    (`['model', 'expert']`), not inverted (`['expert', 'model']`).
-   **Use `[gate | up]` Concatenation Instead of Per-Shard Interleaving for
    Prefused EP MoE (PR #5988)**: In `_fuse_moe_weights`
    (`utils/model_creation_utils.py`), check
    `_fused_moe_kernel_uses_ep(config, wi_sharding.mesh)` before fusing `wi_0`
    and `wi_1` into `wi`: TP fused MoE expects per-shard interleaved
    `[g0|u0|g1|u1|...]`, whereas EP fused MoE splits the unsharded fused axis in
    half (`[gate | up]`).
-   **Skip Untouched KV-Sharing Cache Entries in `scatter_layer_kv_caches`
    (PR #6081)**: When scattering updated per-layer KV caches back into the
    runner's physical buffer list (`integration/vllm/hybrid_cache_utils.py`),
    skip any layer entry that is still the exact gathered input object so
    KV-sharing layers do not overwrite their donor layer's updated cache.
-   **Pin Tunix `scan_axis=1`, Slice Before Casting, & Separate
    `rollout_weight_dtype` (PR #6234, PR #5009)**: Because Tunix's
    `transfer_state_directly` unstacks axis `1` unconditionally, vLLM
    weight-sync callers targeting `MaxTextForCausalLM` must assert
    `param_scan_axis == 1`. In `integration/vllm/weight_converter.py`, slice
    stacked `local_layers` tensors before casting dtypes, validate exact slot
    count (`val.shape[slot_axis] == self.cycle - 1`), and resolve `target_dtype`
    via `config.rollout_weight_dtype` before `weight_dtype`.
-   **Expose Explicit `segment_ids` on `TunixMaxTextAdapter` & Avoid Fork-Only
    Pickling Hacks (PR #5100)**: `TunixMaxTextAdapter.__call__`
    (`integration/tunix/tunix_adapter.py`) must declare an explicit
    `segment_ids` parameter rather than relying on `**kwargs` because Tunix
    gates forwarding on signature inspection. For `reward_num_workers`, remember
    Tunix uses `forkserver` (fresh interpreters), so registering dynamic modules
    in parent `sys.modules` fails in workers with `ModuleNotFoundError`.
-   **Avoid Duplicate `profiler.deactivate()` Calls & Conflicting RL
    `profiler_options` (PR #5807, PR #5562)**: Do not call
    `profiler.deactivate()` unconditionally after a training loop when
    `Profiler.maybe_deactivate_profiler` already fires inside the loop, and in
    `train_rl.py` keep `RLTrainingConfig(profiler_options=None)` whenever
    `rl_profiler_config` is used.
