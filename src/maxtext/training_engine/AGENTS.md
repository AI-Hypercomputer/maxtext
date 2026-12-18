# Training Engine Agent Guidelines

This directory is undergoing refactoring to turn `MaxTextTrainingEngine` into a clean, shared training engine for both pre-training and post-training (RL/SFT).

## Current Goals

### 1. Three-Class Engine Hierarchy and Strict Dependency Isolation
* Split `MaxTextTrainingEngine` into three classes with clear ownership:
  * `BaseTrainingEngine`: lean, dependency-free core owning compiled micro-batch step execution (`fwd_bwd`, `accumulate`, `update`, `eval_step`, `fwd_only`), gradient accumulation, sharding/Zero-1, optimizer host offload, and a thin checkpointing seam. It must have **zero** direct or transitive imports/dependencies on `tunix`, `vllm`, or Raiden.
  * `PreTrainingEngine(BaseTrainingEngine)`: pre-training specialization (also free of `tunix`, `vllm`, and Raiden) exposing a minimal step/metrics surface that integrates directly with MaxText's shared pre-training infrastructure.
  * `RLTrainingEngine(BaseTrainingEngine)`: RL/post-training specialization owning Tunix adapters and `tunix.sft.utils` re-exports (`TunixMaxTextAdapter`, `tunix.sft.utils.LossOutput`, `tunix.sft.utils.WeightedMetric` via `abstract_engine.py`, preserving `test_shared_types_are_tunix_classes`), boundary normalization from `BaseTrainingEngine`'s `tunix`-free weighted-metric structs to `tunix.sft.utils.WeightedMetric`, `MetricsBuffer`/`get_metrics()`, rollout weight conversion and sync (`set_target_state`, `set_rollout_mesh_shapes`, `prepare_weight_sync`, `release_weight_sync`), and conformance to upstream `tunix.rl.train.AbstractTrainer`. Keep `MaxTextTrainingEngine = RLTrainingEngine` as a transitional alias.
* Re-parent `AbstractMaxTextEngine` onto `BaseTrainingEngine` so non-GRPO ahead-of-time (XAOT) compilation runs with zero `tunix`, `vllm`, or Raiden dependencies, while keeping GRPO AOT (`grpo_engine_compile.py`) isolated on the RL side.

### 2. Keep `BaseTrainingEngine` Lean and Reuse Shared MaxText Infrastructure
Avoid duplicating pre-training subsystems inside `training_engine/`:
* **Profiling**: Do not put profiler lifecycle management or `MicroStepProfiler` on `BaseTrainingEngine`. Keep lightweight `StepTraceAnnotation` / `TraceAnnotation` markers inside the engine, and drive `src/maxtext/common/profiler.py` (`Profiler`) from the outer training loop. Keep `MicroStepProfiler` scoped to `RLTrainingEngine` only where needed for backward compatibility with existing RL callers/tests.
* **Metrics and throttling**: Share a `tunix`-free weighted-metric structure (`(unreduced_sum, denominator, eps, min_denom)` with structural matching, rather than importing `tunix.sft.utils.WeightedMetric`) and lightweight per-step device-side metric accumulation on `BaseTrainingEngine`, without embedding `MetricsLogger` or a `MetricsLogger`-coupled `InflightThrottler` on `BaseTrainingEngine`. `RLTrainingEngine` normalizes plain `tunix`-free weighted metrics to `tunix.sft.utils.WeightedMetric` at the Tunix boundary so `isinstance` checks on Tunix loss outputs remain intact. Pre-training callers should use `src/maxtext/common/metric_logger.py` (`MetricLogger`), which already provides batched `jax.device_get` and 1-step deferred backpressure. Keep `MetricsBuffer` / `MetricsRecorder` history, `get_metrics()`, and legacy throttler behavior scoped to `RLTrainingEngine` for Tunix compatibility; if dispatch-depth throttling is needed outside RL, keep it decoupled from metric logging.
* **Checkpointing**: Keep checkpointing behind a thin seam on `BaseTrainingEngine` (building on `src/maxtext/common/checkpoint_context.py` and Orbax v1). Converge forward into a single shared Orbax v1 checkpoint manager (planned `src/maxtext/common/checkpoint_manager.py`) that preserves `training_engine/checkpointing.py`'s Pathways and colocated-Python safety checks alongside `src/maxtext/common/checkpointing.py`'s pre-training checkpointables, rather than maintaining separate checkpointing implementations.
* **AOT compilation**: Keep `AbstractMaxTextEngine` compiling the engine's actual 3-kernel lowering path (`fwd_bwd`, `accumulate`, `update`), and share pure topology/mesh, serialization, and memory-report utilities with `src/maxtext/trainers/pre_train/train_compile.py` (extracting shared utilities rather than duplicating them).

## APIs and Code Structure
* `RLTrainingEngine` (`MaxTextTrainingEngine`) targets upstream Tunix's `tunix.rl.train.AbstractTrainer` contract. `maxtext_engine_test.py`'s `test_conforms_to_tunix_abstract_trainer` iterates `AbstractTrainer.__abstractmethods__` and reports upstream contract drift as a failing test.
* Any public API change on `BaseTrainingEngine`, `PreTrainingEngine`, `RLTrainingEngine`, or `AbstractTrainingEngine` must be clearly justified in the PR description.

## Configs
* Place config flags in the categories that they belong to (e.g., checkpointing settings in `Checkpointing`, rollout-specific settings in `vllm` such as `vllm.rollout_fp8_moe`).
* Place config flags that are specific to `maxtext_engine` and Tunix (such as `CompileConfig` for standalone AOT compilation) in `src/maxtext/configs/maxtext_engine_types.py` rather than flooding `src/maxtext/configs/base.yml` or `src/maxtext/configs/types.py`.
* MaxText should be configured using Pydantic config and not via environment variables. Replace environment variables with config flags.
* Avoid defensive `getattr(config, "flag_name", None)`; read `config.flag_name` directly. Update unit tests to use Pydantic configs as needed.
* If config flags are added, renamed, or moved, clearly document the change in the PR description so execution scripts can be updated accordingly.

## Documentation and Comments
* Comments and docstrings must explain the current state of the code from first principles. Do not write comments that describe how the code is different from deleted code, legacy implementations, or prior branches (e.g., avoid "diff-style" explanations comparing against removed paths). A reader who never saw the old code should be able to understand the comment entirely from context.

## Engine Design and Complexity Rules
* **Single compiled execution path (no eager mode)**: All engine kernels (`fwd_bwd`, `accumulate`, `update`, `eval_step`, `fwd_only`) execute as compiled XLA programs via a single `.lower().compile()` path—either ahead of time via `compile(dummy_data)` or lazily on first call when `dummy_data` is omitted. Never add un-jitted eager execution paths, `_compile_requested` flags, or duplicate eager/compiled branches and parameterized test cases.
* **Fail fast — no silent or degraded fallback modes**: Never catch broad exceptions or structural/treedef mismatches to fall back to slower execution, per-step recompilation loops, or skipped updates with a warning (e.g., no pure-state disable fallbacks, no uncomparable-signature recompile fallbacks, no silent `isinstance` skips). Fix the root cause (such as popping ephemeral `nnx.Intermediate`s before splitting model state) or raise a clear `TypeError`/`ValueError` immediately.
* **Enforce invariants once — no defensive clutter**: Validate invariants at `__init__` and property setters (`self._mesh` is non-`None` after `_build_model`; `model` is `nnx.Module`; `optimizer` is `nnx.Optimizer`; `state` is `TrainStateNNX`) and rely on them throughout the class. Do not scatter `if self._mesh is None`, `if state is not None`, or `getattr(self._state, "model", ...)` checks across methods.
* **Single state-settling invariant**: `_settle_state()` always places train-state leaves onto their target mesh, Zero-1, and pinned-host offload shardings in one idempotent pass. Do not add partial pre-compile settling modes (such as `shard_zero1=False`).
* **No test-only helpers or impossible lifecycle paths in production code**: Keep unused adapters, loss wrappers, and test fixtures in `tests/`, not `maxtext_engine.py`. Do not add production branches or tests for impossible lifecycle interleavings (such as calling standalone XAOT `compile_kernels()` mid-accumulation).

## Tests
* Our CI is struggling due to too many tests. Do not add redundant tests; prefer adding cases to existing test files instead of creating new ones.
* Check and report how long it takes to run the tests in a given file before and after your change, and look for ways to make tests faster.
* Verify that base/pre-training engine and non-GRPO AOT tests remain importable and runnable without `tunix` or `vllm`.
