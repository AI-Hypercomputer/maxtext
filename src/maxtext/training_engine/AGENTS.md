This directory is undergoing significant refactoring.
Our current goal is to port code from the `atwigg/mlperf` branch into `main`.
However, we want to fix some hacks that were added during the MLPerf rush.
Some hacky features that were added in the MLPerf branch are not going to be ported. Consult with the user which features they want to keep.

Here are the refactoring rules:

## APIs and code structure
* We want to preserve the `AbstractTrainer` APIs. The MLPerf branch added several new APIs. Any API change must be clearly justified in PR descriptions.
* `MaxTextTrainingEngine` targets upstream Tunix's `tunix.dist_rl.train.AbstractTrainer` contract, and only that one. The MLPerf branch's Tunix carries a second, parallel contract in `tunix.experimental.train` whose trainer methods (`model_scope`, `prepare_fwd_bwd_input` / `wait_for_device`, `GCSWeightSync` in `prepare_weight_sync`) exist nowhere upstream. Do not port them: upstream has no caller, so they would be dead API. `maxtext_engine_test.py`'s `test_conforms_to_tunix_abstract_trainer` iterates `AbstractTrainer.__abstractmethods__`, so it reports upstream contract drift as a failing test; follow that, not the MLPerf branch's method list.

## Configs
The execution scripts for this code currently live in the Tunix `atwigg/mlperf` branch under the `experimental` directory. Check if the features that we are porting were actually used in the final MLPerf submission.

* Place config flags in the categories that they belong to (e.g., checkpointing settings in `Checkpointing`, rollout-specific settings in `vllm` such as `vllm.rollout_fp8_moe`, etc.).
* Place config flags that are specific to `maxtext_engine` and Tunix (such as `CompileConfig` for standalone AOT compilation) in `src/maxtext/configs/maxtext_engine_types.py` rather than flooding `src/maxtext/configs/base.yml` or `src/maxtext/configs/types.py`.
* MaxText should be configured using Pydantic config and not via environment variables. Replace environment variables with config flags.
* AI agents tend to use defensive `getattr(config, "flag_name", None)`. We should directly use `config.flag_name` instead. Some unit tests might need to be updated to use Pydantic to avoid test failures.

If config flags are changed according to the rules above, clearly document this in the PR description so that the execution scripts can be updated accordingly.

## Documentation and Comments
* Comments and docstrings must explain the current state of the code from first principles. Do not write comments that describe how the code is different from deleted code, legacy implementations, or prior branches (e.g., avoid "diff-style" explanations comparing against removed paths). A reader who never saw the old code should be able to understand the comment entirely from context.

## Engine Design and Complexity Rules
* **Single compiled execution path (no eager mode)**: All engine kernels (`fwd_bwd`, `accumulate`, `update`, `eval_step`, `fwd_only`) execute as compiled XLA programs via a single `.lower().compile()` path—either ahead of time via `compile(dummy_data)` or lazily on first call when `dummy_data` is omitted. Never add un-jitted eager execution paths, `_compile_requested` flags, or duplicate eager/compiled branches and parameterized test cases.
* **Fail fast — no silent or degraded fallback modes**: Never catch broad exceptions or structural/treedef mismatches to fall back to slower execution, per-step recompilation loops, or skipped updates with a warning (e.g., no pure-state disable fallbacks, no uncomparable-signature recompile fallbacks, no silent `isinstance` skips). Fix the root cause (such as popping ephemeral `nnx.Intermediate`s before splitting model state) or raise a clear `TypeError`/`ValueError` immediately.
* **Enforce invariants once — no defensive clutter**: Validate invariants at `__init__` and property setters (`self._mesh` is non-`None` after `_build_model`; `model` is `nnx.Module`; `optimizer` is `nnx.Optimizer`; `state` is `TrainStateNNX`) and rely on them throughout the class. Do not scatter `if self._mesh is None`, `if state is not None`, or `getattr(self._state, "model", ...)` checks across methods.
* **Single state-settling invariant**: `_settle_state()` always places train-state leaves onto their target mesh, Zero-1, and pinned-host offload shardings in one idempotent pass. Do not add partial pre-compile settling modes (such as `shard_zero1=False`).
* **No test-only helpers or impossible lifecycle paths in production code**: Keep unused adapters, loss wrappers, and test fixtures in `tests/`, not `maxtext_engine.py`. Do not add production branches or tests for impossible lifecycle interleavings (such as calling standalone XAOT `compile_kernels()` mid-accumulation).

# Tests
* Our CI is struggling due to too many tests. Don't add redundant tests. Prefer to use existing test files
instead of creating new ones. Check and report how long it takes to run the tests in a given file before
and after your change. Think if the test can be made faster.
